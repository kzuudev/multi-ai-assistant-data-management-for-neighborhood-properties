import os
import warnings
from io import BytesIO

import matplotlib.pyplot as plt
import torch

from PIL import Image, UnidentifiedImageError
from transformers import CLIPModel, CLIPProcessor

from azure.storage.blob import BlobServiceClient
from azure.ai.contentsafety import ContentSafetyClient
from azure.ai.contentsafety.models import AnalyzeImageOptions, ImageData
from azure.core.credentials import AzureKeyCredential


# Reduce unnecessary library warnings and progress messages.
warnings.filterwarnings(
    "ignore",
    message="Field.*conflict with protected namespace",
)

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"


class MultimodalDataAgent:
    """
    Retrieve, moderate, and compare house images.

    Uses:
    - Azure Blob Storage for image retrieval.
    - Azure AI Content Safety for image moderation.
    - Hugging Face CLIP for visual similarity.
    """

    def __init__(
        self,
        model_name="openai/clip-vit-base-patch32",
        azure_conn_str=None,
        container_name=None,
        content_safety_endpoint=None,
        content_safety_key=None,
    ):
        # Load the pretrained CLIP model once for inference.
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.eval()

        # Prepare images using the processor associated with CLIP.
        self.processor = CLIPProcessor.from_pretrained(model_name)

        # Limit downloaded image size to reduce memory exhaustion risks.
        self.max_image_bytes = 10 * 1024 * 1024

        # Cache images already downloaded and approved by Content Safety.
        # Suitable for a small training dataset.
        self._image_cache = {}

        # Validate the Azure Blob Storage configuration.
        if not azure_conn_str or not container_name:
            raise ValueError(
                "Azure Blob Storage connection and container are required."
            )

        # Initialize the Blob Storage service and container clients.
        self.blob_service = BlobServiceClient.from_connection_string(
            azure_conn_str
        )

        self.container_client = self.blob_service.get_container_client(
            container_name
        )

        # Validate Azure AI Content Safety configuration.
        if not content_safety_endpoint or not content_safety_key:
            raise ValueError(
                "Azure AI Content Safety endpoint and key are required."
            )

        # Initialize the Content Safety client.
        self.content_safety_client = ContentSafetyClient(
            endpoint=content_safety_endpoint,
            credential=AzureKeyCredential(content_safety_key),
        )

    # ============================================
    # IMAGE VALIDATION
    # ============================================

    def __validate_image(self, image_bytes):
        """
        Validate image size and decode it as RGB.
        """

        if len(image_bytes) > self.max_image_bytes:
            raise ValueError("Image exceeds the allowed size.")

        try:
            # Decode the image and normalize its color representation.
            with Image.open(BytesIO(image_bytes)) as image:
                return image.convert("RGB")

        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("Invalid or unsupported image.") from exc

    # ============================================
    # LOAD IMAGE FROM AZURE
    # ============================================

    def __load_image_from_blob(self, blob_name):
        """
        Download an image, analyze its safety, and return a PIL image.

        Previously validated images are reused from memory.
        """

        # Reuse previously approved images to avoid repeated API calls.
        if blob_name in self._image_cache:
            return self._image_cache[blob_name]

        print("\n" + "=" * 80)
        print(f"Analyzing image: {blob_name}")

        # Retrieve the requested image from Azure Blob Storage.
        blob_client = self.container_client.get_blob_client(blob_name)

        # Check the blob size before downloading it.
        properties = blob_client.get_blob_properties()

        if properties.size > self.max_image_bytes:
            raise ValueError("Blob exceeds the allowed image size.")

        # Download the image as bytes.
        image_bytes = blob_client.download_blob().readall()

        # Validate the image format and size.
        image = self.__validate_image(image_bytes)

        # Prepare the Content Safety analysis request.
        request = AnalyzeImageOptions(
            image=ImageData(content=image_bytes)
        )

        # Analyze the image using Azure AI Content Safety.
        response = self.content_safety_client.analyze_image(request)

        # Examine the severity reported for each content category.
        unsafe_content = False

        print("\nContent Safety Results:")

        for category in response.categories_analysis:
            print(
                f"Category: {category.category} | "
                f"Severity: {category.severity}"
            )

            # Apply a conservative moderation policy.
            if category.severity is None or category.severity > 0:
                unsafe_content = True

        if unsafe_content:
            raise ValueError(
                "Image failed content safety validation."
            )

        print("Image passed content safety validation.")

        # Cache only images that passed validation and moderation.
        self._image_cache[blob_name] = image

        return image

    # ============================================
    # LOAD LOCAL IMAGE
    # ============================================

    def __load_image(self, path):
        """
        Load and validate the local query image.
        """

        # Check the file size before opening it.
        if os.path.getsize(path) > self.max_image_bytes:
            raise ValueError("Query image exceeds the allowed size.")

        with Image.open(path) as image:
            return image.convert("RGB")

    # ============================================
    # IMAGE SIMILARITY
    # ============================================

    def __compute_similarity_blob(
        self,
        query_image,
        blob_name,
    ):
        """
        Calculate cosine similarity between the query image
        and a validated Azure Blob image.
        """

        # Retrieve the candidate image from Azure Blob Storage.
        blob_image = self.__load_image_from_blob(blob_name)

        # Convert both images into CLIP-compatible tensors.
        inputs = self.processor(
            images=[query_image, blob_image],
            return_tensors="pt",
        )

        # Generate image embeddings without gradient tracking.
        with torch.inference_mode():
            outputs = self.model.get_image_features(**inputs)

        # Extract embeddings from the model output.
        if isinstance(outputs, torch.Tensor):
            embeddings = outputs
        else:
            embeddings = outputs.pooler_output

        # Normalize the vectors for cosine similarity.
        embeddings = embeddings / embeddings.norm(
            dim=-1,
            keepdim=True,
        ).clamp(min=1e-12)

        # Calculate similarity using the normalized vectors.
        similarity = torch.dot(
            embeddings[0],
            embeddings[1],
        ).item()

        return similarity

    # ============================================
    # FIND SIMILAR HOUSES
    # ============================================

    def find_similar(
        self,
        query_image_path,
        prefix="",
        top_k=3,
    ):
        """
        Find the top-k visually similar house images.

        Returns:
            matches: List of (similarity, blob_name, address).
            query_image: PIL image used for comparison.
        """

        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")

        # Load the query image only once.
        query_image = self.__load_image(query_image_path)

        results = []

        print("\n" + "=" * 80)
        print("Searching Azure Blob Storage for similar house images")
        print("=" * 80)

        # Retrieve the list of available blobs once.
        blob_list = list(
            self.container_client.list_blobs(
                name_starts_with=prefix
            )
        )

        print("Blob count:", len(blob_list))

        for blob in blob_list:
            blob_name = blob.name

            # Process only supported image extensions.
            if not blob_name.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                continue

            try:
                # Compare the query image with the candidate image.
                similarity = self.__compute_similarity_blob(
                    query_image,
                    blob_name,
                )

                # Convert the filename into a readable property label.
                address = os.path.splitext(
                    os.path.basename(blob_name)
                )[0].replace("_", " ")

                results.append(
                    (similarity, blob_name, address)
                )

            except ValueError:
                # Skip images rejected by validation or moderation.
                print(f"Image rejected: {blob_name}")

            except Exception:
                # Do not expose internal Azure errors to end users.
                print(f"Unable to process image: {blob_name}")

        # Rank results by similarity, highest first.
        results.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        # Return the highest-ranked images and the query image.
        return results[:top_k], query_image

    # ============================================
    # DISPLAY RESULTS
    # ============================================

    def show_results(self, query_img, matches):
        """
        Display the query image and its top matching house images.
        """

        total_images = len(matches) + 1

        plt.figure(
            figsize=(4 * total_images, 4)
        )

        # Display the original query image.
        plt.subplot(1, total_images, 1)
        plt.imshow(query_img)
        plt.title("Query")
        plt.axis("off")

        # Display matching images with similarity scores.
        for index, (score, blob_name, address) in enumerate(
            matches,
            start=2,
        ):
            # Reuse the cached image when available.
            image = self.__load_image_from_blob(blob_name)

            plt.subplot(1, total_images, index)
            plt.imshow(image)

            plt.title(
                f"{address}\nSimilarity: {score:.3f}"
            )

            plt.axis("off")

        plt.tight_layout()
        plt.show()