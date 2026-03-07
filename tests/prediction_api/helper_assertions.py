def check_hash(actual_hash: str | bytes, expected_hash: bytes):
    if actual_hash != expected_hash:
        raise ValueError(f"wrong hash: '{actual_hash}' != '{expected_hash}'")
