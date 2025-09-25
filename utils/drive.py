import os
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from io import BytesIO
from oauth2client.service_account import ServiceAccountCredentials

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

def get_drive_service(creds_json_path: str):
    creds = ServiceAccountCredentials.from_json_keyfile_name(creds_json_path, scopes=SCOPES)
    service = build('drive', 'v3', credentials=creds)
    return service

def download_folder(service, folder_id: str, dest_folder: str):
    """
    Download only PDF files in a Drive folder to local dest_folder.
    """

    os.makedirs(dest_folder, exist_ok=True)

    # List only PDF files in the folder
    query = f"'{folder_id}' in parents and mimeType = 'application/pdf' and trashed = false"
    results = service.files().list(
        q=query,
        fields="files(id, name)"
    ).execute()
    items = results.get('files', [])

    for item in items:
        file_id = item['id']
        name = item['name']
        request = service.files().get_media(fileId=file_id)
        fh = BytesIO()
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            status, done = downloader.next_chunk()

        # Save PDF to disk
        with open(os.path.join(dest_folder, name), "wb") as f:
            f.write(fh.getvalue())

