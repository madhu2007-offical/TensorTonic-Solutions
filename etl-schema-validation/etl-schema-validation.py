def validate_records(records: list, schema: list) -> list:
    """
    Returns a list of result dictionaries.
    """
    results = []

    for idx, record in enumerate(records):
        errors = []

        for rule in schema:
            col = rule["column"]
            expected_type = rule["type"]
            nullable = rule.get("nullable", False)

            # 1. Missing check
            if col not in record:
                errors.append(f"{col}: missing")
                continue

            val = record[col]

            # 2. Nullability check
            if val is None:
                if not nullable:
                    errors.append(f"{col}: null")
                continue

            # 3. Type check (booleans must not count as int or float)
            is_bool = isinstance(val, bool)
            if expected_type == "int":
                type_ok = isinstance(val, int) and not is_bool
            elif expected_type == "float":
                type_ok = isinstance(val, (int, float)) and not is_bool
            elif expected_type == "str":
                type_ok = isinstance(val, str)
            else:
                type_ok = False

            if not type_ok:
                actual_type = type(val).__name__
                errors.append(f"{col}: expected {expected_type}, got {actual_type}")
                continue

            # 4. Inclusive range check (only for numeric types after passing type check)
            if expected_type in ("int", "float"):
                min_val = rule.get("min")
                max_val = rule.get("max")
                if (min_val is not None and val < min_val) or (
                    max_val is not None and val > max_val
                ):
                    errors.append(f"{col}: out of range")

        results.append(
            {
                "record_index": idx,
                "is_valid": len(errors) == 0,
                "errors": errors,
            }
        )

    return results