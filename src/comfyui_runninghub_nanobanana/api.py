import io
import time
import json

import requests
import torch
import numpy as np
from PIL import Image


# ======================================
# -------- 0. CONSTANTS ----------------
# ======================================

BASE_URL = "https://www.runninghub.ai"
UPLOAD_URL = "https://www.runninghub.cn/openapi/v2/media/upload/binary"
QUERY_URL = f"{BASE_URL}/openapi/v2/query"

ENDPOINTS = {
    "third_party": {
        "edit": f"{BASE_URL}/openapi/v2/rhart-image-n-pro/edit",
        "text-to-image": f"{BASE_URL}/openapi/v2/rhart-image-n-pro/text-to-image",
    },
    "official": {
        "edit": f"{BASE_URL}/openapi/v2/rhart-image-n-pro-official/edit",
        "text-to-image": f"{BASE_URL}/openapi/v2/rhart-image-n-pro-official/text-to-image",
    },
}


# ======================================
# -------- 1. IMAGE UPLOAD -------------
# ======================================

def upload_image(api_key, image_tensor):
    """Upload a ComfyUI IMAGE tensor to RunningHub. Returns download_url string."""
    # ComfyUI tensors are (B, H, W, C) float32 [0,1]
    img_np = image_tensor[0].cpu().numpy()
    img_pil = Image.fromarray((img_np * 255).astype(np.uint8))

    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    buf.seek(0)

    resp = requests.post(
        UPLOAD_URL,
        headers=_auth_header(api_key),
        files={"file": ("image.png", buf, "image/png")},
        timeout=60,
    )
    resp.raise_for_status()
    body = resp.json()
    print(f"[NanoBananaPro] Upload response: {json.dumps(body)[:500]}")

    if body.get("code") != 0:
        raise RuntimeError(f"Upload failed: {body.get('msg', 'unknown error')}")

    download_url = body.get("data", {}).get("download_url")
    if not download_url:
        raise RuntimeError(f"Upload succeeded but no download_url in response: {json.dumps(body)[:300]}")
    return download_url


# ======================================
# -------- 2. TASK SUBMIT & POLL -------
# ======================================

def _auth_header(api_key):
    return {"Authorization": f"Bearer {api_key}"}


def submit_task(api_key, endpoint_url, payload):
    """POST a task to an endpoint. Returns taskId string."""
    resp = requests.post(endpoint_url, json=payload, headers=_auth_header(api_key), timeout=30)
    resp.raise_for_status()
    body = resp.json()

    # v2 response: {taskId, status, errorCode, errorMessage, ...}
    if body.get("errorCode") and body["errorCode"] != "0":
        raise RuntimeError(f"Submit failed [{body['errorCode']}]: {body.get('errorMessage', 'unknown')}")

    task_id = body.get("taskId")
    if not task_id:
        raise RuntimeError(f"Submit succeeded but no taskId in response: {json.dumps(body)[:300]}")
    return task_id


def poll_result(api_key, task_id, interval=5, max_attempts=60):
    """Poll query endpoint until SUCCESS or FAILED. Returns full response dict on SUCCESS."""
    for attempt in range(max_attempts):
        resp = requests.post(
            QUERY_URL,
            json={"taskId": task_id},
            headers=_auth_header(api_key),
            timeout=30,
        )
        resp.raise_for_status()
        body = resp.json()

        if body.get("errorCode") and body["errorCode"] != "0":
            raise RuntimeError(f"Query failed [{body['errorCode']}]: {body.get('errorMessage', 'unknown')}")

        status = body.get("status", "")
        print(f"[NanoBananaPro] Poll {attempt+1}/{max_attempts}: {status}")

        if status == "SUCCESS":
            return body
        if status in ("FAILED", "CANCELLED"):
            reason = body.get("failedReason", body.get("errorMessage", "unknown"))
            raise RuntimeError(f"Task {status}: {reason}")

        time.sleep(interval)

    raise RuntimeError(f"Task timed out after {max_attempts * interval}s")


# ======================================
# -------- 3. IMAGE DOWNLOAD -----------
# ======================================

def download_image_as_tensor(url):
    """Download image URL → torch tensor (B, H, W, C) float32 [0,1]."""
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()

    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)  # (1, H, W, C)
