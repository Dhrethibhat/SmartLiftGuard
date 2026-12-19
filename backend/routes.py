from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import Optional
from fastapi.responses import FileResponse, StreamingResponse
import os

from camera_service import generate_camera_frames, stop_camera, get_live_status
from database import get_all_detections
from access_service import process_access
from video_service import (
    save_uploaded_video,
    process_uploaded_video,
    OUTPUT_DIR
)

router = APIRouter()


# 1. GET DETECTION HISTORY

@router.get("/detections")
def get_detections():

    records = get_all_detections()
    detections = []

    for row in records:
        detections.append({
            "id": row[0],
            "person_category": row[1],
            "id_type": row[2],
            "uniform_status": row[3],
            "access_decision": row[4],
            "siren_status": row[5],
            "detection_time": row[6]
        })

    return {"detections": detections}


# 2. DASHBOARD SUMMARY

@router.get("/summary")
def get_summary():

    records = get_all_detections()

    total = len(records)
    allowed = 0
    not_allowed = 0
    siren_count = 0

    for row in records:

        if row[4] == "ALLOWED":
            allowed += 1

        elif row[4] == "NOT ALLOWED":
            not_allowed += 1

        if row[5] == "SIREN":
            siren_count += 1

    return {
        "total_detections": total,
        "allowed": allowed,
        "not_allowed": not_allowed,
        "siren_activations": siren_count
    }


# 3. ACCESS REQUEST MODEL

class AccessRequest(BaseModel):

    person_category: str = "person"
    id_type: Optional[str] = None
    uniform_detected: bool = False
    third_year_detected: bool = False
    wheelchair_detected: bool = False
    authorized_person_accompanying: bool = False


# 4. CHECK ACCESS

@router.post("/check-access")
def check_person_access(request: AccessRequest):

    result = process_access(
        person_category=request.person_category,
        id_type=request.id_type,
        uniform_detected=request.uniform_detected,
        third_year_detected=request.third_year_detected,
        wheelchair_detected=request.wheelchair_detected,
        authorized_person_accompanying=request.authorized_person_accompanying
    )

    return result


# 5. UPLOAD RECORDED VIDEO

@router.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):

    return save_uploaded_video(file)


# 6. PROCESS RECORDED VIDEO

@router.post("/process-video/{filename}")
def process_video(filename: str):

    try:
        return process_uploaded_video(filename)

    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
    except RuntimeError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# 7. VIEW PROCESSED VIDEO

@router.get("/processed-video/{filename}")
def get_processed_video(filename: str):

    filename = os.path.basename(filename)
    file_path = os.path.join(OUTPUT_DIR, filename)

    if not os.path.isfile(file_path):
        raise HTTPException(
            status_code=404,
            detail="Processed video not found."
        )

    return FileResponse(
        file_path,
        media_type="video/mp4",
        filename=filename
    )


# 8. LIVE CAMERA STREAM

@router.get("/live-camera")
def live_camera():

    return StreamingResponse(
        generate_camera_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# 9. STOP CAMERA

@router.post("/stop-camera")
def stop_live_camera():

    stop_camera()

    return {
        "message": "Camera stopped successfully"
    }


# 10. LIVE CAMERA STATUS

@router.get("/live-status")
def live_camera_status():

    return get_live_status()