# # =================================================================
# # LAMBDA 1: serializeImageData
# # =================================================================

import json
import boto3
import base64

s3 = boto3.client('s3')

def serialize_image_data_handler(event, context):
    """A function to serialize target data from S3 — tolerant to both event shapes."""
    # Accept either:
    # 1) event = { "s3_bucket": "...", "s3_key": "..." }
    # 2) event = { "body": { "s3_bucket": "...", "s3_key": "..." } }
    # 3) event = { "body": "{\"s3_bucket\":\"...\",\"s3_key\":\"...\"}" }  (stringified body)
    payload = event.get("body", event)

    # If body is a JSON string, parse it
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            # leave it as-is — will raise a clear KeyError below
            pass

    # Debug logging (helps when running) - optional
    print("serializeImageData payload keys:", list(payload.keys()) if isinstance(payload, dict) else type(payload))

    # Extract S3 info (raise helpful error if missing)
    try:
        key = payload["s3_key"]
        bucket = payload["s3_bucket"]
    except (TypeError, KeyError) as e:
        raise KeyError(f"serializeImageData expected 's3_bucket' and 's3_key' in payload; got keys: {list(payload.keys()) if isinstance(payload, dict) else payload}") from e

    # Download the data from s3 to /tmp/image.png
    s3.download_file(bucket, key, '/tmp/image.png')

    # Read and base64-encode
    with open("/tmp/image.png", "rb") as f:
        image_data = base64.b64encode(f.read())

    # Return a standard API-style response with 'body' so downstream lambdas that expect event['body'] work
    return {
        'statusCode': 200,
        'body': {
            "image_data": image_data.decode('utf-8'),
            "s3_bucket": bucket,
            "s3_key": key,
            "inferences": []
        }
    }



# =================================================================
# LAMBDA 2: classifyImage
# =================================================================

import sagemaker
import base64
import json
from sagemaker.serializers import IdentitySerializer

# Fill this in with the name of your deployed model endpoint
# IMPORTANT: Replace this with your actual endpoint name
# ENDPOINT = "image-classification-2025-08-24-14-12-47-606"
ENDPOINT = "image-classification-2025-08-24-20-45-25-635"

def classify_image_handler(event, context):
    
    # The real data payload is nested inside the 'body' of the input event.
    # We'll extract it first.
    payload = event['body']

    # Decode the image data from the payload
    image = base64.b64decode(payload['image_data'])

    # Instantiate a Predictor
    predictor = sagemaker.predictor.Predictor(
        endpoint_name=ENDPOINT,
        sagemaker_session=sagemaker.Session()
    )

    # For this model the IdentitySerializer needs to be "image/png"
    predictor.serializer = IdentitySerializer("image/png")
    
    # Make a prediction:
    inferences = predictor.predict(image)
    
    # Add the inferences to our payload
    payload["inferences"] = json.loads(inferences.decode('utf-8'))
    
    # Return the updated payload as the new body, so the next
    # Lambda function can access it correctly.
    return {
        'statusCode': 200,
        'body': payload 
    }



# =================================================================
# LAMBDA 3: filterLowConfidence
# =================================================================

import json

# VITAL: Lower the threshold to a realistic value for your new model.
THRESHOLD = 0.65 

# VITAL: Create a list of class names. This MUST match the order from your
# label_map in the notebook: {8:0, 48:1, 1:2, 95:3, 14:4}
CLASS_NAMES = ['bicycle', 'motorcycle', 'automobile', 'truck', 'bus']


def filter_low_confidence_handler(event, context):
    
    # The real data payload is nested inside the 'body' of the input event.
    payload = event['body']
    
    # Grab the inferences list
    inferences = payload['inferences']
    
    # Find the highest confidence score
    confidence_score = max(inferences)
    
    # Check if the highest confidence score is above our threshold
    if confidence_score < THRESHOLD:
        raise Exception(f"THRESHOLD_CONFIDENCE_NOT_MET: Max confidence was {confidence_score:.2f}, which is below the threshold of {THRESHOLD}.")

    # --- Data Enrichment ---
    # Find the index of the highest score to determine the predicted class
    predicted_index = inferences.index(confidence_score)
    predicted_class = CLASS_NAMES[predicted_index]
    
    # Add the new, human-readable information to our payload
    payload['predicted_class'] = predicted_class
    payload['confidence_score'] = confidence_score
    
    # For clarity, you can remove the raw inferences list from the final output if you want
    # del payload['inferences'] 
    
    # Return the enriched payload. This is the final, valuable output of your workflow.
    return {
        'statusCode': 200,
        'body': payload
    }