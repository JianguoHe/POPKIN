"""Utilities for appending tabular results."""

import os


def atomic_append_csv(target_file, df):
    """Append a DataFrame to a CSV file with an exclusive file lock.

    The file is locked immediately after low-level opening to avoid a race
    window between checking file size and writing rows.
    """
    import fcntl

    # Open at the file-descriptor level.
    fd = os.open(str(target_file), os.O_WRONLY | os.O_CREAT)

    try:
        # Lock before wrapping the descriptor as a Python file object.
        fcntl.flock(fd, fcntl.LOCK_EX)

        # Read the true file size from the descriptor.
        file_size = os.fstat(fd).st_size

        # Move to the end for append semantics.
        os.lseek(fd, 0, os.SEEK_END)

        # Convert to a file object and write rows.
        with os.fdopen(fd, 'a') as f:
            if file_size == 0:
                df.to_csv(f, header=True, index=False)
            else:
                df.to_csv(f, header=False, index=False)

    except Exception:
        # Close manually only on error; normal completion is handled by fdopen.
        os.close(fd)
        raise
