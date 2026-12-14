import uuid
from pathlib import Path

from fastapi import UploadFile

from config.settings import STORAGE_ROOT, MAX_UPLOAD_MB
from ingestion.validation import validate_filename


async def save_uploaded_file(upload: UploadFile) -> dict:
    original_name = validate_filename(
        upload.filename or ""
    )

    extension = Path(original_name).suffix.lower()
    file_id = str(uuid.uuid4())

    # Keep the original name in metadata, not in the disk path.
    destination_folder = STORAGE_ROOT / file_id
    destination_folder.mkdir(parents=True, exist_ok=False)

    destination = destination_folder / f"original{extension}"
    size_bytes = 0
    maximum = MAX_UPLOAD_MB * 1024 * 1024

    try:
        with destination.open("wb") as output:
            while True:
                chunk = await upload.read(1024 * 1024)

                if not chunk:
                    break

                size_bytes += len(chunk)

                if size_bytes > maximum:
                    raise ValueError(
                        f"File exceeds {MAX_UPLOAD_MB} MB."
                    )

                output.write(chunk)

        if size_bytes == 0:
            raise ValueError("The uploaded file is empty.")

        return {
            "file_id": file_id,
            "original_name": original_name,
            "extension": extension,
            "mime_type": (
                upload.content_type
                or "application/octet-stream"
            ),
            "storage_path": str(destination.resolve()),
            "size_bytes": size_bytes,
        }

    except Exception:
        destination.unlink(missing_ok=True)

        try:
            destination_folder.rmdir()
        except OSError:
            pass

        raise

    finally:
        await upload.close()