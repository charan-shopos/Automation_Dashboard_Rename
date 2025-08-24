from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse, JSONResponse
import tempfile
import os
import shutil
import zipfile
from typing import List, Optional, Set, Dict, Any
import json
import cv2
import mediapipe as mp
import logging
from io import BytesIO

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Face Detection Image Renamer", version="1.0.0")

def cleanup_temp_directory(temp_dir: str):
    """Background task to clean up temporary directory."""
    try:
        shutil.rmtree(temp_dir, ignore_errors=True)
        logger.info(f"Temporary directory cleaned up: {temp_dir}")
    except Exception as e:
        logger.error(f"Error cleaning up temp directory: {str(e)}")

def create_zip_from_directory(directory: str) -> BytesIO:
    """Create a ZIP file from a directory and return it as BytesIO buffer."""
    zip_buffer = BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(directory):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, directory)
                zipf.write(file_path, arcname)
    
    # Verify ZIP contents
    zip_buffer.seek(0)
    with zipfile.ZipFile(zip_buffer, 'r') as verify_zip:
        zip_contents = verify_zip.namelist()
        logger.info(f"ZIP created with {len(zip_contents)} files")
    
    # Reset buffer position for reading
    zip_buffer.seek(0)
    return zip_buffer

class FaceDetectionProcessor:
    def __init__(self, min_confidence: float = 0.5, max_face_bottom_ratio: float = 0.65, min_face_height_px: int = 40):
        self.min_confidence = min_confidence
        self.max_face_bottom_ratio = max_face_bottom_ratio
        self.min_face_height_px = min_face_height_px
        
        # Initialize MediaPipe
        mp_face_detection = mp.solutions.face_detection
        self.face_detection = mp_face_detection.FaceDetection(
            model_selection=1, 
            min_detection_confidence=min_confidence
        )
    
    def is_face_visible_mediapipe(self, img_path: str) -> bool:
        """Check if image has a valid face according to the specified rules."""
        image = cv2.imread(img_path)
        if image is None:
            return False
        
        height, _, _ = image.shape
        results = self.face_detection.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        if not results.detections:
            return False

        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            y_min = bbox.ymin
            box_height = bbox.height

            # Convert normalized coordinates to pixels
            face_top = int(y_min * height)
            face_bottom = int((y_min + box_height) * height)

            # Check face bottom ≤ 0.65 * image_height and face height ≥ 40px
            if face_bottom > height * self.max_face_bottom_ratio or (face_bottom - face_top) < self.min_face_height_px:
                continue
            return True

        return False
    
    def next_closeup_name(self, existing_names: Set[str], ext: str) -> str:
        """Generate next available closeup name avoiding collisions."""
        index = 1
        while True:
            new_name = f"closeup({index}){ext}"
            if new_name not in existing_names:
                return new_name
            index += 1
    
    def process_images(self, input_dir: str, output_dir: str) -> Dict[str, Any]:
        """Process all images in the input directory tree and copy to output with renaming."""
        valid_exts = ('.jpg', '.jpeg', '.png', '.webp')
        results = {
            'total': 0,
            'renamed': 0,
            'kept': 0,
            'errors': 0,
            'files': []
        }
        
        # Track existing names per folder to avoid collisions
        folder_names = {}
        
        # First pass: copy all image files to output directory preserving structure
        for root, dirs, files in os.walk(input_dir):
            # Create corresponding output directory
            rel_path = os.path.relpath(root, input_dir)
            output_root = os.path.join(output_dir, rel_path)
            os.makedirs(output_root, exist_ok=True)
            
            # Initialize folder names tracking
            if output_root not in folder_names:
                folder_names[output_root] = set()
            
            # Copy all image files first
            for file in files:
                if file.lower().endswith(valid_exts):
                    src_path = os.path.join(root, file)
                    dst_path = os.path.join(output_root, file)
                    shutil.copy2(src_path, dst_path)
                    folder_names[output_root].add(file)
        
        # Second pass: process and rename files that need it
        for root, dirs, files in os.walk(input_dir):
            rel_path = os.path.relpath(root, input_dir)
            output_root = os.path.join(output_dir, rel_path)
            
            image_files = [f for f in files if f.lower().endswith(valid_exts)]
            if not image_files:
                continue

            for file in image_files:
                src_path = os.path.join(root, file)
                results['total'] += 1
                
                try:
                    valid_face = self.is_face_visible_mediapipe(src_path)
                    
                    if not valid_face:
                        # Need to rename - find next available closeup name
                        ext = os.path.splitext(file)[1]
                        new_name = self.next_closeup_name(folder_names[output_root], ext)
                        
                        # Rename the copied file in output directory
                        old_path = os.path.join(output_root, file)
                        new_path = os.path.join(output_root, new_name)
                        os.rename(old_path, new_path)
                        
                        # Update tracking
                        folder_names[output_root].remove(file)
                        folder_names[output_root].add(new_name)
                        
                        results['renamed'] += 1
                        results['files'].append({
                            'original_name': file,
                            'new_name': new_name,
                            'action': 'renamed',
                            'reason': 'no_valid_face',
                            'error': None
                        })
                    else:
                        # Keep original name
                        results['kept'] += 1
                        results['files'].append({
                            'original_name': file,
                            'new_name': file,
                            'action': 'kept',
                            'reason': 'valid_face_found',
                            'error': None
                        })
                        
                except Exception as e:
                    results['errors'] += 1
                    results['files'].append({
                        'original_name': file,
                        'new_name': file,
                        'action': 'error',
                        'reason': 'processing_error',
                        'error': str(e)
                    })
        
        logger.info(f"Processing complete. Total: {results['total']}, Renamed: {results['renamed']}, Kept: {results['kept']}, Errors: {results['errors']}")
        return results
    
    def cleanup(self):
        """Clean up MediaPipe resources."""
        if hasattr(self, 'face_detection'):
            self.face_detection.close()

@app.get("/health")
async def health_check():
    """Health check endpoint for n8n."""
    return {"ok": True}

@app.post("/process")
async def process_images(
    background_tasks: BackgroundTasks,
    zip_file: Optional[UploadFile] = File(None, description="Single ZIP file containing images"),
    files: Optional[List[UploadFile]] = File(None, description="Multiple individual image files"),
    return_zip: bool = Form(True, description="Return processed ZIP when true, JSON report when false"),
    min_confidence: float = Form(0.5, description="MediaPipe face detection confidence threshold"),
    max_face_bottom_ratio: float = Form(0.65, description="Maximum face bottom position ratio (0.65 = 65% of image height)"),
    min_face_height_px: int = Form(40, description="Minimum face height in pixels")
):
    """
    Process images for face detection and rename those without valid faces.
    
    Accepts either:
    - zip_file: Single ZIP containing images in any subfolder structure
    - files[]: Multiple individual image files
    
    Returns either:
    - ZIP file with processed images (when return_zip=true)
    - JSON report (when return_zip=false)
    """
    
    logger.info("=== Starting image processing request ===")
    
    # Validate input
    if not zip_file and not files:
        raise HTTPException(status_code=400, detail="Either zip_file or files must be provided")
    
    if zip_file and files:
        raise HTTPException(status_code=400, detail="Provide either zip_file OR files, not both")
    
    # Create temporary directories
    temp_dir = tempfile.mkdtemp()
    input_dir = os.path.join(temp_dir, "input")
    output_dir = os.path.join(temp_dir, "output")
    
    try:
        os.makedirs(input_dir)
        os.makedirs(output_dir)
        
        # Extract uploaded content
        if zip_file:
            logger.info(f"Processing ZIP file: {zip_file.filename}")
            
            # Handle ZIP file upload
            if not zip_file.filename.lower().endswith('.zip'):
                raise HTTPException(status_code=400, detail="zip_file must be a ZIP file")
            
            # Save ZIP to temp location
            zip_path = os.path.join(temp_dir, "upload.zip")
            
            # Reset file pointer and read content
            zip_file.file.seek(0)
            with open(zip_path, "wb") as f:
                shutil.copyfileobj(zip_file.file, f)
            
            # Extract ZIP
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(input_dir)
                
        else:
            # Handle individual file uploads
            for file in files:
                if file.filename:
                    file_path = os.path.join(input_dir, file.filename)
                    with open(file_path, "wb") as f:
                        shutil.copyfileobj(file.file, f)
        
        # Process images
        processor = FaceDetectionProcessor(
            min_confidence=min_confidence,
            max_face_bottom_ratio=max_face_bottom_ratio,
            min_face_height_px=min_face_height_px
        )
        
        try:
            results = processor.process_images(input_dir, output_dir)
            
            # Add manifest.json to output directory
            manifest_path = os.path.join(output_dir, "manifest.json")
            with open(manifest_path, 'w') as f:
                json.dump(results, f, indent=2)
            
            if return_zip:
                # Create ZIP in memory BEFORE cleanup
                zip_buffer = create_zip_from_directory(output_dir)
                
                # Schedule cleanup as background task (after response is sent)
                background_tasks.add_task(cleanup_temp_directory, temp_dir)
                
                # Return the ZIP from memory
                return StreamingResponse(
                    BytesIO(zip_buffer.getvalue()),
                    media_type="application/zip",
                    headers={"Content-Disposition": "attachment; filename=processed_images.zip"}
                )
            else:
                # Schedule cleanup as background task
                background_tasks.add_task(cleanup_temp_directory, temp_dir)
                # Return JSON report
                return JSONResponse(content=results)
                
        finally:
            processor.cleanup()
            
    except Exception as e:
        logger.error(f"Processing error: {str(e)}", exc_info=True)
        # Schedule cleanup even on error
        background_tasks.add_task(cleanup_temp_directory, temp_dir)
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 