# End-to-End Serverless MLOps Workflow for Vehicle Classification

## Project Overview

This project implements a complete, production-ready, serverless MLOps pipeline on AWS for the fictional logistics company, **Scones Unlimited**. The core business problem is to automatically identify the vehicle type (e.g., bicycle, motorcycle, car) of a delivery driver from an image. This classification allows the company to optimize delivery assignments, routing drivers with bicycles to nearby orders and those with cars or motorcycles to farther destinations.

The solution leverages AWS SageMaker for model training and deployment, orchestrated by a robust, event-driven workflow using AWS Step Functions and AWS Lambda. This project goes beyond a simple model deployment by incorporating multi-class classification, automated confidence-based filtering, and real-time failure notifications, demonstrating a scalable and resilient architecture.

## Architecture

The entire workflow is orchestrated by AWS Step Functions. When a new image is uploaded to an S3 bucket (or a new execution is triggered manually), the state machine begins processing.

![Architecture Diagram](Images/Rubric%20architecture.png)

**Workflow Steps:**
1.  **Start:** The workflow is initiated with a JSON payload containing the S3 location of an image.
2.  **Store Initial Input:** A Pass state stores the initial S3 bucket and key in workflow variables for later use in error notifications.
3.  **Serialize Image Data:** A Lambda function (`serializeImageData`) downloads the image from S3, base64-encodes it, and passes the encoded string to the next step.
4.  **Classify Image:** A second Lambda (`classifyImage`) invokes the deployed SageMaker endpoint, passing the image data to get a prediction. This Lambda has a custom Layer containing the SageMaker SDK.
5.  **Filter Low Confidence:** A third Lambda (`filterLowConfidence`) analyzes the prediction.
    *   **If Confidence is HIGH:** The function enriches the payload with the predicted class name and confidence score, and the workflow succeeds.
    *   **If Confidence is LOW:** The function raises an exception, which is caught by the Step Function's error handler.
6.  **Failure Notification (Error Path):** If any step fails, an SNS `Publish` state is triggered, sending a formatted email alert containing key details about the failure and the input that caused it.

## Technology Stack

*   **ML & Data:** AWS SageMaker, Python, Pandas, Matplotlib, Scikit-learn
*   **Serverless & Orchestration:** AWS Lambda, AWS Step Functions
*   **Infrastructure & Ops:** AWS S3, AWS IAM, AWS SNS (for notifications), AWS CloudWatch (for logging)
*   **Development & SDKs:** Boto3, Jupyter Notebooks

## Key Features

*   **Multi-Class Image Classification:** The SageMaker model is trained on the CIFAR-100 dataset to classify 5 different types of vehicles: bicycles, motorcycles, automobiles, trucks, and buses.
*   **Serverless Orchestration:** The entire inference pipeline is managed by an AWS Step Function, providing reliability, state management, and clear visualization of the workflow.
*   **Automated Confidence-Based Filtering:** A dedicated Lambda function intercepts low-confidence predictions, preventing uncertain data from being processed and triggering an error state.
*   **Real-time Failure Notifications:** The Step Function is integrated with Amazon SNS to send immediate, detailed email alerts upon any workflow failure, enabling rapid response.
*   **Transfer Learning for Improved Accuracy:** The model leverages a pre-trained ResNet base and fine-tuning to achieve robust performance without overfitting, a critical technique for working with smaller datasets.

## Project Structure

```
project_rubric/
|-- Images/
|   |-- Successful prediction step function.png   # Screenshot of a successful run
|   |-- Below threshold prediction step function.png # Screenshot of a failed run
|   |-- Alert email on below threshold prediction.png # Screenshot of the SNS email
|-- starter.ipynb                                # The Jupyter Notebook for data staging, training, and deployment
|-- lambdaChain.asl.json                         # The exported JSON definition of the AWS Step Function
|-- lambda.py                                    # Contains the code for all three Lambda functions
|-- readme.md                                    # This README file
```

## Results and Analysis

The initial goal was to extend a binary classifier to a more useful 5-class vehicle model.

### Overcoming the Overfitting Challenge
An initial attempt to train the 5-class model from scratch resulted in severe overfitting. The training accuracy soared above 97%, while the validation accuracy plateaued at a disappointing ~75%. This indicated the model was merely memorizing the training data.

To solve this, **Transfer Learning** was implemented by setting the `use_pretrained_model=1` hyperparameter. This leveraged a model pre-trained on the massive ImageNet dataset. The result was a far more robust and well-generalized model with a final validation accuracy of **~72%**, where the training and validation accuracies were closely aligned.

## Workflow in Action

#### Successful Prediction
When the model's highest confidence score is above the `0.65` threshold, the workflow completes successfully, enriching the output with the predicted class name and score.

![Successful Prediction](Images/Successful%20prediction%20step%20function.png)

#### Low-Confidence Failure
When the model's confidence is below the threshold, the `filterLowConfidence` step intentionally fails. The Step Function's `Catch` block correctly routes the execution to the failure path.

![Low-Confidence Failure](Images/Below%20threshold%20prediction%20step%20function.png)

#### Automated Alerting
Upon failure, the SNS state is invoked, sending a detailed email that includes the S3 location of the problematic image and the specific error message, enabling immediate operational awareness.

![SNS Alert Email](Images/Alert%20email%20on%20below%20threshold%20prediction.png)

## Challenges and Learnings

This project was a deep dive into the practical challenges of deploying serverless ML applications. The most significant challenge was correctly configuring the **AWS Lambda Layer** for the `classifyImage` function. This involved a multi-step debugging process:
1.  **Initial `ImportModuleError`:** The base Lambda runtime did not include the `sagemaker` library.
2.  **Python Version Incompatibility:** The initial layer, built in a SageMaker Notebook environment (Python 3.12), contained libraries with syntax (`set[str]`) incompatible with the Lambda runtime (Python 3.8).
3.  **System Library Incompatibility:** Further refinement revealed that the version of `urllib3` installed was incompatible with the Lambda runtime's older OpenSSL version.

The final, robust solution involved using `pip` with platform-specific flags (`--platform manylinux2014_x86_64`, `--python-version 3.8`) to build a layer with perfectly compatible binaries for all dependencies. This journey highlighted the critical importance of matching the build environment to the target deployment environment.

## Cleanup

To avoid incurring AWS charges, it is essential to clean up all created resources. The primary resources to delete are:
1.  The SageMaker Endpoint
2.  The deployed SageMaker Model
3.  The three Lambda Functions
4.  The Step Function State Machine
5.  The SNS Topic
6.  The contents of the S3 bucket (or the bucket itself)