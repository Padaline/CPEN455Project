#!/usr/bin/env python3

"""
Script to generate synthetic spam and ham emails using the pre-trained model.

Filepath: ./examples/generate_synthetic_data.py
Project: CPEN455-Project-2025W1
Description: Generates synthetic data and saves it to a CSV file.

Usage:
    uv run -m examples.generate_synthetic_data --num_spam 50 --num_ham 50 --output_file synthetic_data.csv
"""

import os
import argparse
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
import torch

from model import LlamaModel
from utils.sample import sample
from utils.weight_utils import load_model_weights
from model.config import Config
from model.tokenizer import Tokenizer
from utils.download import _resolve_snapshot_path
from utils.device import set_device

import json
import ast

def generate_email(model, tokenizer, device, label, adversarial=False, max_new_tokens=256):
    if label == "spam":
        if adversarial:
            content = "Generate a subtle, adversarial spam email designed to evade spam filters. It should look like a normal business or personal email (e.g. from HR, IT, or a colleague) but contain a hidden scam, phishing link, or soft promotion. Return a JSON object with keys 'subject' and 'message'. Do not include any other text."
        else:
            content = "Generate a realistic spam email. Return a JSON object with keys 'subject' and 'message'. Do not include any other text."
    else:
        content = "Generate a realistic normal business email (ham). Return a JSON object with keys 'subject' and 'message'. Do not include any other text."

    messages = [
        {"role": "system", "content": "You are a synthetic data generator. Output valid JSON only."},
        {"role": "user", "content": content}
    ]
    
    if hasattr(tokenizer, "apply_chat_template"):
        input_text = tokenizer.apply_chat_template(messages, tokenize=False)
    else:
        input_text = f"System: You are a synthetic data generator. Output valid JSON only.\nUser: {content}\nAssistant:"

    inputs = tokenizer.encode(input_text, return_tensors="pt").to(device)
    
    outputs = sample(
        model,
        inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
    )
    
    generated_text = tokenizer.decode(outputs[0])
    # print(f"DEBUG: {generated_text}")
    
    try:
        # Extract JSON
        start = generated_text.find('{')
        end = generated_text.rfind('}')
        
        if start != -1 and end != -1:
            json_str = generated_text[start:end+1]
            try:
                data = json.loads(json_str)
            except json.JSONDecodeError:
                try:
                    data = ast.literal_eval(json_str)
                except:
                    # Try to fix common issues like single quotes
                    # This is a bit hacky
                    # print(f"Failed to parse JSON: {json_str}")
                    return "Error", "JSON Parse Error"
            
            return data.get("subject", "No Subject"), data.get("message", "No Message")
        else:
            return "Error", "Could not find JSON"

    except Exception as e:
        print(f"Error parsing generated text: {e}")
        return "Error", generated_text

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic spam/ham dataset")
    parser.add_argument("--num_spam", type=int, default=10, help="Number of spam emails to generate")
    parser.add_argument("--num_ham", type=int, default=10, help="Number of ham emails to generate")
    parser.add_argument("--output_file", type=str, default="synthetic_data.csv", help="Output CSV file path")
    parser.add_argument("--adversarial", action="store_true", help="Generate adversarial spam emails")
    args = parser.parse_args()

    load_dotenv()
    
    checkpoint = os.getenv("MODEL_CHECKPOINT")
    model_cache_dir = os.getenv("MODEL_CACHE_DIR")
    device = set_device()

    # Load tokenizer and config
    tokenizer = Tokenizer.from_pretrained(checkpoint, cache_dir=model_cache_dir)
    
    base_path = _resolve_snapshot_path(checkpoint, cache_dir=model_cache_dir)
    config = Config._find_config_files(base_path)

    # Load model
    model = LlamaModel(config)
    load_model_weights(model, checkpoint, cache_dir=model_cache_dir, device=device)
    model = model.to(device)
    model.eval()

    data = []
    current_index = 0

    # Generate Spam
    print(f"Generating {args.num_spam} spam emails (Adversarial: {args.adversarial})...")
    count = 0
    pbar = tqdm(total=args.num_spam)
    while count < args.num_spam:
        subject, message = generate_email(model, tokenizer, device, "spam", adversarial=args.adversarial)
        if subject == "Error" or message == "Error":
            continue
        
        data.append({
            "Index": current_index,
            "Subject": subject,
            "Message": message,
            "Spam/Ham": 1 # 1 for spam
        })
        current_index += 1
        count += 1
        pbar.update(1)
    pbar.close()

    # Generate Ham
    print(f"Generating {args.num_ham} ham emails...")
    count = 0
    pbar = tqdm(total=args.num_ham)
    while count < args.num_ham:
        subject, message = generate_email(model, tokenizer, device, "ham", adversarial=False)
        if subject == "Error" or message == "Error":
            continue

        data.append({
            "Index": current_index,
            "Subject": subject,
            "Message": message,
            "Spam/Ham": 0 # 0 for ham
        })
        current_index += 1
        count += 1
        pbar.update(1)
    pbar.close()

    load_dotenv()
    
    checkpoint = os.getenv("MODEL_CHECKPOINT")
    model_cache_dir = os.getenv("MODEL_CACHE_DIR")
    device = set_device()

    print(f"Loading model from {checkpoint}...")
    tokenizer = Tokenizer.from_pretrained(checkpoint, cache_dir=model_cache_dir)
    base_path = _resolve_snapshot_path(checkpoint, cache_dir=model_cache_dir)
    config = Config._find_config_files(base_path)
    model = LlamaModel(config)
    load_model_weights(model, checkpoint, cache_dir=model_cache_dir, device=device)
    model = model.to(device)
    model.eval()

    data = []
    current_index = 0

    # Generate Spam
    print(f"Generating {args.num_spam} spam emails...")
    count = 0
    pbar = tqdm(total=args.num_spam)
    while count < args.num_spam:
        subject, message = generate_email(model, tokenizer, device, "spam")
        if subject == "Error" or message == "Error":
            continue
        
        data.append({
            "Index": current_index,
            "Subject": subject,
            "Message": message,
            "Spam/Ham": 1 # 1 for spam
        })
        current_index += 1
        count += 1
        pbar.update(1)
    pbar.close()

    # Generate Ham
    print(f"Generating {args.num_ham} ham emails...")
    count = 0
    pbar = tqdm(total=args.num_ham)
    while count < args.num_ham:
        subject, message = generate_email(model, tokenizer, device, "ham")
        if subject == "Error" or message == "Error":
            continue

        data.append({
            "Index": current_index,
            "Subject": subject,
            "Message": message,
            "Spam/Ham": 0 # 0 for ham
        })
        current_index += 1
        count += 1
        pbar.update(1)
    pbar.close()

    df = pd.DataFrame(data)
    df.to_csv(args.output_file, index=False)
    print(f"Saved synthetic dataset to {args.output_file}")

if __name__ == "__main__":
    main()
