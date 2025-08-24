import os
import torch
from vllm import LLM, SamplingParams
from PIL import Image
from io import BytesIO
import pickle
import traceback
from flask import Flask, request
import ray
import asyncio

os.environ["VLLM_USE_V1"] = "0"

app = Flask(__name__)

# Global variables
yes_no_idx = [7414, 2308, 2806]  # Token indices for "Yes" and "No"
workers = []  # Ray actors for each GPU

class LogitsSpy:
    def __init__(self):
        self.processed_logits: list[torch.Tensor] = []
    def __call__(self, token_ids: list[int], logits: torch.Tensor):
        self.processed_logits.append(logits)
        return logits

@ray.remote(num_gpus=1)
class ModelWorker:
    def __init__(self, gpu_id):
        self.gpu_id = gpu_id
        self.llm = None
        self.load_model()
    
    def load_model(self):
        """Load the Qwen2-VL model using vLLM on specific GPU"""
        self.llm = LLM("/mnt/data/checkpoints/Qwen/Qwen2-VL-7B-Instruct/")
        print(f"vLLM model loaded on GPU {self.gpu_id}")
    
    def evaluate_single_image(self, image_bytes, prompt, thinking=False):
        """Evaluate a single image and return Yes probability"""
        try:
            # Convert bytes to PIL Image
            image = Image.open(BytesIO(image_bytes), formats=["jpeg"])
            
            # Construct conversation for vLLM
            conversation = [
                {"role": "system", "content": "You are a helpful assistant"},
                {
                    "role": "user",
                    "content": [{
                        "type": "image_pil",
                        "image_pil": image
                    }, {
                        "type": "text",
                        "text": f"""请判断上面的图片是否符合下面的要求：
{prompt}
判断该图片的描述是否符合要求。你的审核必须严格，不能"勉强"。你只需要回答Yes或No或Not Sure，不要回答其他内容。
"""
                    }],
                },
            ]

            # Perform inference using vLLM with LogitsSpy
            logits_spy = LogitsSpy()
            sampling_params = SamplingParams(max_tokens=1, logits_processors=[logits_spy])
            outputs = self.llm.chat(conversation, sampling_params=sampling_params)
            
            if thinking:
                print(f"GPU {self.gpu_id}: {outputs[0].outputs[0].text}")
            
            # Calculate Yes probability from captured logits
            if logits_spy.processed_logits:
                probs = torch.softmax(logits_spy.processed_logits[0][yes_no_idx], dim=-1)
                print(f"probs: {probs}")
                yes_prob = probs[0].item()  # Index 0 corresponds to "Yes"
                return yes_prob
            else:
                print(f"No logits captured on GPU {self.gpu_id}")
                return 0.0

        except Exception as e:
            print(f"Error processing image on GPU {self.gpu_id}: {str(e)}")
            return 0.0  # Default score on error


def initialize_ray_workers(num_gpus=8):
    """Initialize Ray workers on multiple GPUs"""
    global workers
    
    # Initialize Ray
    if not ray.is_initialized():
        ray.init()
    
    # Create workers for each GPU
    workers = []
    for gpu_id in range(num_gpus):
        worker = ModelWorker.remote(gpu_id)
        workers.append(worker)
    
    print(f"Initialized {num_gpus} Ray workers")
    return workers

async def evaluate_images_async(image_bytes_list, prompts):
    """Evaluate images using Ray workers for parallel processing"""
    global workers
    
    if not workers:
        raise RuntimeError("Ray workers not initialized")
    
    # Distribute tasks across workers
    tasks = []
    for i, (image_bytes, prompt) in enumerate(zip(image_bytes_list, prompts)):
        worker_idx = i % len(workers)
        worker = workers[worker_idx]
        task = worker.evaluate_single_image.remote(image_bytes, prompt)
        tasks.append(task)
    
    # Wait for all tasks to complete
    scores = ray.get(tasks)
    return scores


def evaluate_images(image_bytes_list, prompts):
    """Synchronous wrapper for async evaluation"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        scores = loop.run_until_complete(evaluate_images_async(image_bytes_list, prompts))
        return scores
    finally:
        loop.close()


@app.route("/", methods=["POST"])
def inference():
    print(f"received POST request from {request.remote_addr}")
    data = request.get_data()

    try:
        # expects a dict with "images" and "modifications"
        # images: (batch_size,) of image pairs (original, modified) as PIL Images or JPEG bytes
        # modifications: (batch_size,) of modification requirement strings
        data = pickle.loads(data)

        image_bytes_list = data["images"]  # Keep as bytes for Ray workers
        prompts = data["prompts"]

        print(f"Got {len(image_bytes_list)} images")

        # Evaluate images using Ray workers and get Yes probabilities as scores
        scores = evaluate_images(image_bytes_list, prompts)

        response = {"scores": scores}
        response = pickle.dumps(response)
        returncode = 200
    except KeyError as e:
        response = f"KeyError: {str(e)}"
        print(data)
        response = response.encode("utf-8")
        returncode = 500
    except Exception as e:
        response = traceback.format_exc()
        print(response)
        response = response.encode("utf-8")
        returncode = 500

    return response, returncode


if __name__ == "__main__":
    # Initialize Ray workers instead of loading model directly
    num_gpus = int(os.environ.get("NUM_GPUS", 8))
    initialize_ray_workers(num_gpus)
    
    print(f"Starting Flask server with {num_gpus} Ray workers...")
    app.run(host="0.0.0.0", port=12341, debug=False)
