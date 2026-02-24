import time
import json

from .api import (
    ENDPOINTS,
    upload_image,
    submit_task,
    poll_result,
    download_image_as_tensor,
)


# ======================================
# -------- 0. NODE CLASS ---------------
# ======================================

class RH_NanoBananaPro:
    """RunningHub Nano Banana Pro — Image Edit (I2I) & Text-to-Image (T2I) with endpoint fallback."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {"default": "", "tooltip": "RunningHub API key"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "resolution": (["1k", "2k", "4k"],),
                "endpoint_mode": (["auto_fallback", "third_party_only", "official_only"],),
            },
            "optional": {
                "image": ("IMAGE",),
                "aspect_ratio": (["auto", "1:1", "3:4", "4:3", "16:9", "9:16"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "execute"
    CATEGORY = "RunningHub"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    # ---- helpers ----

    def _endpoint_list(self, mode):
        """Return list of endpoint keys to try based on mode."""
        if mode == "auto_fallback":
            return ["third_party", "official"]
        if mode == "third_party_only":
            return ["third_party"]
        return ["official"]

    def _build_payload(self, prompt, resolution, aspect_ratio, image_url=None):
        """Build the API request payload. aspectRatio is T2I-only (official edit rejects it)."""
        payload = {"prompt": prompt, "resolution": resolution}
        if image_url:
            payload["imageUrls"] = [image_url]
        else:
            ratio = "1:1" if (not aspect_ratio or aspect_ratio == "auto") else aspect_ratio
            payload["aspectRatio"] = ratio
        return payload

    # ---- main entry ----

    def execute(self, api_key, prompt, resolution, endpoint_mode, **kwargs):
        image = kwargs.get("image")
        aspect_ratio = kwargs.get("aspect_ratio", "auto")
        t0 = time.time()

        # Determine mode: edit (I2I) vs text-to-image (T2I)
        image_url = None
        if image is not None:
            mode = "edit"
            image_url = upload_image(api_key, image)
            print(f"[NanoBananaPro] Image URL: {image_url}")
        else:
            mode = "text-to-image"

        payload = self._build_payload(prompt, resolution, aspect_ratio, image_url)
        endpoints_to_try = self._endpoint_list(endpoint_mode)
        print(f"[NanoBananaPro] Prompt: {prompt[:200]}")
        print(f"[NanoBananaPro] Payload: {json.dumps(payload)[:500]}")

        # Try each endpoint in order
        last_error = None
        for ep_key in endpoints_to_try:
            url = ENDPOINTS[ep_key][mode]
            print(f"[NanoBananaPro] Trying {ep_key} endpoint: {url}")
            try:
                task_id = submit_task(api_key, url, payload.copy())
                result = poll_result(api_key, task_id)

                # Extract result image URL from response
                result_url = self._extract_image_url(result)
                img_tensor = download_image_as_tensor(result_url)

                elapsed = round(time.time() - t0, 1)
                info = self._build_info(ep_key, mode, elapsed, result)
                return (img_tensor, info)

            except RuntimeError as e:
                last_error = e
                print(f"[NanoBananaPro] {ep_key} failed: {e}")
                if ep_key != endpoints_to_try[-1]:
                    print(f"[NanoBananaPro] Falling back to next endpoint...")
                continue

        raise RuntimeError(f"All endpoints failed. Last error: {last_error}")

    def _extract_image_url(self, result_data):
        """Extract output image URL from results[0].url in poll response."""
        results = result_data.get("results", [])
        if results and isinstance(results[0], dict):
            url = results[0].get("url", "")
            if url:
                return url
        raise RuntimeError(f"No image URL found in response: {json.dumps(result_data)[:500]}")

    def _build_info(self, endpoint_key, mode, elapsed, result_data):
        """Build the output info string from API response."""
        info = {
            "endpoint": endpoint_key,
            "mode": mode,
            "elapsed_seconds": elapsed,
        }
        # Include usage fields if present
        usage = result_data.get("usage") or {}
        for k, v in usage.items():
            if v is not None:
                info[k] = v
        return json.dumps(info, indent=2)


# ======================================
# -------- 1. NODE REGISTRATION --------
# ======================================

NODE_CLASS_MAPPINGS = {
    "RH_NanoBananaPro": RH_NanoBananaPro,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RH_NanoBananaPro": "RH Nano Banana Pro",
}
