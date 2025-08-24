# Face Detection Image Renamer API

A FastAPI service that processes images using MediaPipe face detection and renames images without valid faces to `closeup(n).ext` format.

## Features

- **Face Detection**: Uses MediaPipe with configurable confidence thresholds
- **Smart Renaming**: Automatically renames images without valid faces to avoid collisions
- **Batch Processing**: Accepts ZIP files or multiple individual images
- **Preserves Structure**: Maintains original folder hierarchy
- **n8n Ready**: Perfect for automation workflows

## Valid Face Rules

- Face bottom ≤ 65% of image height (configurable via `max_face_bottom_ratio`)
- Face height ≥ 40px (configurable via `min_face_height_px`)
- MediaPipe confidence ≥ 0.5 (configurable via `min_confidence`)

## Supported Image Types

- `.jpg`, `.jpeg`, `.png`, `.webp`

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run the API
uvicorn app:app --reload --port 8000
```

### Docker

```bash
# Build image
docker build -t face-renamer-api .

# Run container
docker run -p 8000:8000 face-renamer-api
```

## API Endpoints

### Health Check
```
GET /health
```
Returns: `{"ok": true}`

### Process Images
```
POST /process
```

**Form Parameters:**
- `zip_file`: Single ZIP file containing images (OR)
- `files[]`: Multiple individual image files
- `return_zip`: Boolean (default: true) - return ZIP when true, JSON when false
- `min_confidence`: Float (default: 0.5) - MediaPipe confidence threshold
- `max_face_bottom_ratio`: Float (default: 0.65) - max face bottom position ratio
- `min_face_height_px`: Integer (default: 40) - minimum face height in pixels

## cURL Examples

### ZIP in, ZIP out
```bash
curl -X POST http://localhost:8000/process \
  -F "zip_file=@/path/images.zip" \
  -F "return_zip=true" \
  -o processed.zip
```

### Multiple images, JSON out
```bash
curl -X POST http://localhost:8000/process \
  -F "files=@a.jpg" \
  -F "files=@b.png" \
  -F "return_zip=false"
```

### Custom parameters
```bash
curl -X POST http://localhost:8000/process \
  -F "zip_file=@images.zip" \
  -F "min_confidence=0.7" \
  -F "max_face_bottom_ratio=0.6" \
  -F "min_face_height_px=50" \
  -o processed.zip
```

## n8n Integration

### HTTP Request Node Configuration

1. **Method**: POST
2. **URL**: `http://localhost:8000/process`
3. **Send Binary Data**: Yes
4. **Binary Property**: `zip` (or your preferred property name)
5. **Content Type**: Form-Data

**Form Fields:**
- `zip_file`: Binary data from your ZIP file
- `return_zip`: `true` (to get processed ZIP back)
- `min_confidence`: `0.5` (optional)
- `max_face_bottom_ratio`: `0.65` (optional)
- `min_face_height_px`: `40` (optional)

### Example n8n Workflow

1. **Read Binary Files** → Read your ZIP file
2. **HTTP Request** → Send to this API
3. **Write Binary File** → Save the returned processed ZIP
4. **Extract from Archive** → Extract the processed images

## Response Format

### When `return_zip=true`
Returns a ZIP file containing:
- All processed images (renamed if needed)
- `manifest.json` with processing summary

### When `return_zip=false`
Returns JSON with:
```json
{
  "total": 10,
  "renamed": 3,
  "kept": 7,
  "errors": 0,
  "files": [
    {
      "original_name": "image1.jpg",
      "new_name": "closeup(1).jpg",
      "action": "renamed",
      "reason": "no_valid_face",
      "error": null
    }
  ]
}
```

## Architecture

- **`app.py`**: FastAPI application with endpoints
- **`logic.py`**: Core face detection and renaming logic
- **`requirements.txt`**: Python dependencies
- **`Dockerfile`**: Container configuration

## Error Handling

- Returns HTTP 400 for invalid input
- Returns HTTP 500 for processing errors
- Individual file errors are tracked in the response
- Temporary files are automatically cleaned up

## Performance Notes

- Uses MediaPipe for efficient face detection
- Processes images in memory with minimal disk I/O
- Supports large ZIP files with streaming responses
- Automatic cleanup of temporary resources 