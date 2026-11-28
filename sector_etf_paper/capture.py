"""Capture the first complete Tiingo EOD response for each closed NYSE session."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import exchange_calendars as xcals


ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / 'output/sector-etf-paper'
TICKERS = tuple('XLB XLE XLF XLI XLK XLP XLU XLV XLY'.split())
API = 'https://api.tiingo.com/tiingo/daily'
CALENDAR_VERSION = '4.13.2'
SEED_LAST = date(2026, 11, 27)
JST = ZoneInfo('Asia/Tokyo')
NY = ZoneInfo('America/New_York')
UTC = timezone.utc


def now_utc():
    return datetime.now(UTC)


def calendar(name, first, last):
    if xcals.__version__ != CALENDAR_VERSION:
        raise ValueError(f'Use exchange-calendars=={CALENDAR_VERSION}')
    return xcals.get_calendar(name, start=first, end=last)


def token():
    value = os.environ.get('TIINGO_API_TOKEN', '').strip()
    if not value and os.name == 'nt':
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as key:
                value = winreg.QueryValueEx(key, 'TIINGO_API_TOKEN')[0].strip()
        except FileNotFoundError:
            pass
    if not value:
        raise ValueError('TIINGO_API_TOKEN is unavailable')
    return value


def price(value):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() and result > 0 else None


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.stage-', dir=path.parent) as work:
        temp = Path(work) / path.name
        temp.write_bytes(data)
        try:
            os.link(temp, path)
        except FileExistsError:
            return False
    return True


class Snapshots:
    def __init__(self, local, use_r2=False):
        self.local = local
        self.s3 = None
        if use_r2:
            import boto3
            from botocore.config import Config

            self.bucket = os.environ['SWING_S3_BUCKET']
            prefix = os.environ.get('SWING_S3_PREFIX', 'japan-swing/v1').strip('/')
            self.archive_prefix = prefix
            self.prefix = prefix + '/paper/sector-etf/tiingo-first/'
            endpoint = urlsplit(os.environ['SWING_S3_ENDPOINT'])
            if (endpoint.scheme != 'https' or not endpoint.netloc.endswith('.r2.cloudflarestorage.com')
                    or endpoint.path not in ('', '/') or endpoint.query or endpoint.fragment
                    or endpoint.username or endpoint.password or endpoint.port not in (443, None)):
                raise ValueError('Expected the private Cloudflare R2 S3 endpoint')
            if not all(os.environ.get(name) for name in ('AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY')):
                raise ValueError('R2 credentials are unavailable')
            self.s3 = boto3.client('s3', endpoint_url=endpoint.geturl(), region_name='auto',
                                   config=Config(connect_timeout=3, read_timeout=8,
                                                 retries={'total_max_attempts': 2, 'mode': 'standard'}))

    def remote_read(self, day):
        return self.read_object(f'{self.prefix}{day}.json')

    def read_object(self, key):
        try:
            response = self.s3.get_object(Bucket=self.bucket, Key=key)
        except self.s3.exceptions.ClientError as error:
            if error.response['Error']['Code'] in ('NoSuchKey', '404', 'NotFound'):
                return None
            raise
        with response['Body'] as body:
            return body.read()

    def archived_dates(self):
        known = {path.stem for path in self.local.glob('????-??-??.json')}
        if self.s3 is not None:
            paginator = self.s3.get_paginator('list_objects_v2')
            for page in paginator.paginate(Bucket=self.bucket, Prefix=self.prefix):
                known.update(Path(item['Key']).stem for item in page.get('Contents', [])
                             if item['Key'].endswith('.json'))
        return known

    def read(self, day):
        path = self.local / f'{day}.json'
        if path.is_file():
            return json.loads(path.read_bytes())
        if self.s3 is not None:
            data = self.remote_read(day)
            if data is not None:
                write_once(path, data)
                return json.loads(path.read_bytes())
        return None

    def promote_local(self, day):
        if self.s3 is None:
            raise ValueError('An R2 connection is required')
        path = self.local / f'{day}.json'
        data = path.read_bytes()
        try:
            self.s3.put_object(Bucket=self.bucket, Key=f'{self.prefix}{day}.json', Body=data,
                               ContentType='application/json', IfNoneMatch='*')
        except self.s3.exceptions.ClientError as error:
            if error.response['Error']['Code'] not in ('412', '409', 'PreconditionFailed',
                                                        'ConditionalRequestConflict'):
                raise
        if self.remote_read(day) != data:
            raise ValueError('The archived first snapshot differs from the local snapshot')

    def put(self, day, record):
        data = json_bytes(record)
        if self.s3 is not None:
            try:
                self.s3.put_object(Bucket=self.bucket, Key=f'{self.prefix}{day}.json', Body=data,
                                   ContentType='application/json', IfNoneMatch='*')
            except self.s3.exceptions.ClientError as error:
                if error.response['Error']['Code'] not in ('412', '409', 'PreconditionFailed',
                                                            'ConditionalRequestConflict'):
                    raise
                data = self.remote_read(day)
                if data is None:
                    raise
        return write_once(self.local / f'{day}.json', data)


def fetch_one(ticker, day, api_token):
    query = urlencode({'startDate': day, 'endDate': day, 'format': 'csv', 'resampleFreq': 'daily'})
    request = Request(f'{API}/{ticker}/prices?{query}',
                      headers={'Authorization': f'Token {api_token}', 'Accept': 'text/csv'})
    try:
        with urlopen(request, timeout=12) as response:
            text = response.read().decode('utf-8-sig')
    except HTTPError as error:
        return ticker, None, f'http_{error.code}'
    except (URLError, TimeoutError, UnicodeError):
        return ticker, None, 'response_unavailable'
    rows = list(csv.DictReader(StringIO(text)))
    if len(rows) != 1 or str(rows[0].get('date', ''))[:10] != day.isoformat():
        return ticker, None, 'missing_or_wrong_session'
    opened, closed = (price(rows[0].get(field)) for field in ('open', 'close'))
    if opened is None or closed is None:
        return ticker, None, 'nonpositive_or_invalid_price'
    return ticker, {'open': str(opened), 'close': str(closed),
                    'received_at_utc': now_utc().isoformat()}, None


def capture_day(day, store, schedule, clock=now_utc, retrieve=fetch_one):
    if str(day) not in schedule.index:
        return {'us_date': str(day), 'status': 'us_exchange_closed'}
    session_close = schedule.loc[str(day), 'close'].to_pydatetime()
    if clock() <= session_close:
        return {'us_date': str(day), 'status': 'session_not_finished'}
    if store.read(day) is not None:
        return {'us_date': str(day), 'status': 'already_saved'}
    api_token = token()
    with ThreadPoolExecutor(max_workers=len(TICKERS)) as workers:
        results = list(workers.map(lambda ticker: retrieve(ticker, day, api_token), TICKERS))
    failed = {ticker: error for ticker, _, error in results if error}
    if failed:
        status = 'authentication_error' if any(x in ('http_401', 'http_403') for x in failed.values()) else 'delivery_pending'
        return {'us_date': str(day), 'status': status, 'missing': failed}
    record = {'us_date': str(day), 'source': 'Tiingo EOD raw open/close',
              'session_closed_at_utc': session_close.isoformat(), 'available_at_utc': clock().isoformat(),
              'bars': {ticker: values for ticker, values, _ in results}}
    saved = store.put(day, record)
    return {'us_date': str(day), 'status': 'saved' if saved else 'already_saved'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, default=STATE)
    parser.add_argument('--us-date', type=date.fromisoformat)
    parser.add_argument('--r2', action='store_true')
    parser.add_argument('--promote-local', action='store_true')
    args = parser.parse_args()
    clock = now_utc()
    today = clock.astimezone(NY).date()
    first = args.us_date or SEED_LAST + timedelta(days=1)
    if first > today:
        if args.us_date:
            parser.error('US session date is in the future')
        return
    schedule = calendar('XNYS', first - timedelta(days=10), today + timedelta(days=10)).schedule
    store = Snapshots(args.state / 'tiingo', args.r2)
    if args.promote_local:
        if not args.us_date:
            parser.error('--promote-local requires --us-date')
        store.promote_local(args.us_date)
        print(json.dumps({'us_date': str(args.us_date), 'status': 'private_archive_verified'}))
        return
    known = store.archived_dates() if not args.us_date else set()
    days = [args.us_date] if args.us_date else [index.date() for index, row in schedule.iterrows()
        if first <= index.date() <= today and row['close'] < clock and index.date().isoformat() not in known]
    if not days:
        days = [today]
    for day in reversed(days):
        result = capture_day(day, store, schedule)
        attempted = now_utc()
        result['logged_at_utc'] = attempted.isoformat()
        name = f'{day}-{attempted:%Y%m%dT%H%M%S%fZ}.json'
        write_once(args.state / 'capture_attempts' / name, json_bytes(result))
        print(json.dumps(result), flush=True)
        if result['status'] == 'authentication_error':
            raise SystemExit(2)


if __name__ == '__main__':
    main()
