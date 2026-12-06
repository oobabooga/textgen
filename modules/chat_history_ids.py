import re
from datetime import datetime
from uuid import uuid4


_TIMESTAMP_HISTORY_ID = re.compile(r'[0-9]{8}-[0-9]{2}-[0-9]{2}-[0-9]{2}(?:-[0-9a-f]{32})?')


def generate_history_id():
    return f"{datetime.now().strftime('%Y%m%d-%H-%M-%S')}-{uuid4().hex}"


def is_timestamp_history_id(history_id):
    return _TIMESTAMP_HISTORY_ID.fullmatch(history_id) is not None
