"""Where images, style pictures and job records live: S3 in the cloud, a folder locally."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol


class Store(Protocol):
    def get(self, key: str) -> bytes: ...
    def put(self, key: str, data: bytes, content_type: str) -> None: ...
    def exists(self, key: str) -> bool: ...
    def url(self, key: str, seconds: int) -> str: ...


class S3Store:
    def __init__(self, bucket: str, client: Any = None):
        if client is None:
            import boto3

            client = boto3.client("s3")
        self.s3 = client
        self.bucket = bucket

    def get(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False

    def url(self, key: str, seconds: int) -> str:
        # The bucket stays private; the link works for `seconds`.
        return self.s3.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=seconds
        )


class LocalStore:
    def __init__(self, root: str):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents and p != self.root.resolve():
            raise ValueError(f"key escapes the store: {key}")
        return p

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def put(self, key: str, data: bytes, content_type: str) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def url(self, key: str, seconds: int) -> str:
        return self._path(key).as_uri()


def put_json(store: Store, key: str, obj: Any) -> None:
    store.put(key, json.dumps(obj, indent=2, default=str).encode(), "application/json")


def get_json(store: Store, key: str) -> Any:
    return json.loads(store.get(key))
