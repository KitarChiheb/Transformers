"""
GPT-2 Text Generation - Educational Version for Transformer Beginners

This script demonstrates GPT-2 (a DECODER-ONLY transformer) with extensive
educational commentary connecting to transformer concepts you've learned.

Key Concepts Demonstrated:
1. Tokenization (BPE - Byte Pair Encoding)
2. Embeddings (word → vector conversion)
3. Positional Encoding (tracking word order)
4. Self-Attention (how words relate)
5. Decoder architecture (generating one token at a time)
6. Softmax probabilities (choosing next word)

Author: chiheb kitar
Date: 08/02/2026
Learning Goal: Understand transformers through hands-on coding
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import numpy as np
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')  # Hide minor warnings for cleaner output


# ============================================================================
# PART 1: MODEL SETUP
# ============================================================================

def setup_model_and_tokenizer(model_name: str = "gpt2") -> Tuple[GPT2LMHeadModel, GPT2Tokenizer]:
    """
    Load the GPT-2 model and tokenizer from Hugging Face.
    
    🧠 TRANSFORMER CONCEPT CONNECTION:
    ===================================
    GPT-2 is a DECODER-ONLY transformer 
    
    - NO ENCODER: Unlike the original transformer (for translation)
    - DECODER-ONLY: Just generates text autoregressively (one word at a time)
    - Uses MASKED SELF-ATTENTION: Can only look at previous words
    
    GPT-2 Architecture:
    - 12 layers (each with multi-head attention + feed-forward)
    - 12 attention heads per layer
    - 768 embedding dimensions
    - ~117 million parameters (GPT-2 small)
    
    Args:
        model_name: Which GPT-2 variant to load
                   "gpt2" = small (117M params)
                   "gpt2-medium" = 345M params
                   "gpt2-large" = 774M params
    
    Returns:
        (model, tokenizer) tuple
    """
    print("="*70)
    print("LOADING GPT-2 MODEL")
    print("="*70)
    print(f"Model: {model_name}")
    print(f"Type: Decoder-only Transformer (like we learned!)")
    print(f"Task: Text generation (predicting next word)")
    print()
    
    # Load tokenizer
    # 🎯 The tokenizer implements BPE (Byte-Pair Encoding) - remember from learning!
    print("📝 Loading tokenizer (BPE - Byte Pair Encoding)...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    
    # Load model
    # 🎯 This loads all the learned weights from training
    print("🧠 Loading pre-trained model weights...")
    model = GPT2LMHeadModel.from_pretrained(model_name)
    
    # Set to evaluation mode (disables dropout, etc.)
    model.eval()
    
    # GPT-2 doesn't have a padding token by default, so we set one
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("✅ Model loaded successfully!")
    print(f"   - Vocabulary size: {len(tokenizer)} tokens")
    print(f"   - Parameters: ~117 million")
    print(f"   - Layers: 12")
    print(f"   - Attention heads: 12 per layer")
    print()
    
    return model, tokenizer


# ============================================================================
# PART 2: TOKENIZATION (Text → Numbers)
# ============================================================================

def demonstrate_tokenization(text: str, tokenizer: GPT2Tokenizer) -> Dict[str, torch.Tensor]:
    """
    Show the tokenization process step-by-step.
    
    🧠 TRANSFORMER CONCEPT CONNECTION:
    ===================================
    Remember: Computers only understand numbers, not words!
    
    Tokenization Process:
    1. Text → Tokens (subword units)
    2. Tokens → IDs (numerical representations)
    3. IDs → Embeddings (done by model, shown later)
    
    The Ġ symbol you see means "this token starts a new word" (space before it)
    Example: "Ġfuture" = " future" (with space)
    
    Why Subwords (BPE)?
    - Handles unknown words by breaking into known pieces
    - Smaller vocabulary than word-level
    - "artificial" might be ["art", "ificial"] if "artificial" wasn't in vocab
    """
    print("\n" + "="*70)
    print("🔤 TOKENIZATION DEMONSTRATION")
    print("="*70)
    print(f"Input text: \"{text}\"")
    print()
    
    # Tokenize the text
    encoded = tokenizer(text, return_tensors="pt")
    
    # Get the individual tokens
    tokens = tokenizer.tokenize(text)
    token_ids = encoded["input_ids"][0].tolist()
    
    # Display tokenization breakdown
    print("📊 TOKENIZATION BREAKDOWN:")
    print("-" * 70)
    print(f"{'Token':<20} {'Token ID':<15} {'Notes'}")
    print("-" * 70)
    
    for token, token_id in zip(tokens, token_ids):
        # Explain the Ġ symbol
        if token.startswith('Ġ'):
            note = "← Space before this word"
            display_token = token.replace('Ġ', '▁')  # Use visible space marker
        else:
            note = "← Continues previous word"
            display_token = token
        
        print(f"{display_token:<20} {token_id:<15} {note}")
    
    print("-" * 70)
    print(f"Total tokens: {len(tokens)}")
    print()
    
    # Show what happens next
    print("📌 NEXT STEP (happens inside model):")
    print("   Each token ID will be converted to a 768-dimensional embedding vector")
    print("   Example: Token ID 464 → [0.23, -0.45, 0.67, ..., 0.12] (768 numbers)")
    print()
    
    return encoded


# ============================================================================
# PART 3: SIMPLE GENERATION (Using Hugging Face built-in)
# ============================================================================

def generate_simple(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 0.7,
    do_sample: bool = True
) -> str:
    """
    Generate text using Hugging Face's built-in generate() method.
    
    🧠 TRANSFORMER CONCEPT CONNECTION:
    ===================================
    This uses the complete transformer decoder pipeline:
    
    1. Tokenization: Text → Token IDs
    2. Embedding: Token IDs → Vectors (768-dim)
    3. Positional Encoding: Add position information
    4. Self-Attention (12 heads × 12 layers):
       - Each token attends to all previous tokens
       - Learns relationships (what relates to what)
    5. Feed-Forward Networks: Process attention outputs
    6. Output Layer: 768-dim → Vocabulary size (50,257)
    7. Softmax: Convert to probabilities
    8. Sampling: Pick next token based on probabilities
    9. Repeat: Add new token and generate next one
    
    Parameters Explained:
    - temperature: Controls randomness
      * 0.1 = Very focused (always picks most likely word)
      * 1.0 = Balanced creativity
      * 2.0 = Very random (explores unlikely words)
    
    - do_sample: Whether to sample probabilistically
      * True = Sample from probability distribution
      * False = Always pick highest probability (greedy)
    """
    print("\n" + "="*70)
    print("🎯 TEXT GENERATION (SIMPLE METHOD)")
    print("="*70)
    print(f"Prompt: \"{prompt}\"")
    print(f"Max new tokens: {max_new_tokens}")
    print(f"Temperature: {temperature}")
    print()
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]
    
    print(f"🔢 Starting with {input_ids.shape[1]} input tokens")
    print()
    
    # Generate!
    print("🚀 Generating... (this happens inside the transformer)")
    print()
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode back to text
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print("✅ Generation complete!")
    print()
    print("="*70)
    print("📄 RESULT:")
    print("="*70)
    print(generated_text)
    print("="*70)
    print()
    
    return generated_text


# ============================================================================
# PART 4: STEP-BY-STEP GENERATION (Educational - See Every Step!)
# ============================================================================

def generate_step_by_step(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    max_new_tokens: int = 20,
    temperature: float = 0.7
) -> str:
    """
    Generate text one token at a time, showing what happens at each step.
    
    🧠 TRANSFORMER CONCEPT CONNECTION:
    ===================================
    This manually implements what generate() does automatically.
    You'll see EXACTLY how the transformer generates text!
    
    At each step:
    1. Feed current tokens to model
    2. Model runs through all 12 layers
    3. Get logits (raw scores) for next token
    4. Apply temperature (adjust randomness)
    5. Apply softmax (convert to probabilities)
    6. Sample next token
    7. Add to sequence and repeat
    
    This is AUTOREGRESSIVE generation:
    - Each new token depends on all previous tokens
    - Uses MASKED self-attention (can't peek ahead)
    - Same process GPT uses in ChatGPT!
    """
    print("\n" + "="*70)
    print("🔍 STEP-BY-STEP GENERATION (Educational Mode)")
    print("="*70)
    print(f"Prompt: \"{prompt}\"")
    print(f"We'll generate {max_new_tokens} new tokens, showing each step!")
    print()
    
    # Tokenize starting prompt
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]
    
    print(f"🎬 Starting tokens: {tokenizer.convert_ids_to_tokens(input_ids[0])}")
    print()
    print("="*70)
    
    # Generate loop
    generated_tokens = []
    
    for step in range(max_new_tokens):
        print(f"\n{'='*70}")
        print(f"STEP {step + 1}/{max_new_tokens}")
        print(f"{'='*70}")
        
        # Forward pass through the model
        with torch.no_grad():
            outputs = model(input_ids)
            
        # Get logits for the next token
        # Shape: [batch_size, sequence_length, vocab_size]
        next_token_logits = outputs.logits[0, -1, :]  # Get last position
        
        print(f"📊 Model output: {len(next_token_logits)} logits (one per vocab word)")
        
        # Apply temperature
        # 🎯 Lower temperature = more focused on high probability tokens
        next_token_logits = next_token_logits / temperature
        
        # Convert logits to probabilities using SOFTMAX
        # 🎯 This is the softmax from your learning! Converts to probabilities.
        probs = torch.softmax(next_token_logits, dim=-1)
        
        # Show top 5 most likely next tokens
        top_probs, top_indices = torch.topk(probs, k=5)
        
        print("\n🎯 Top 5 most likely next tokens:")
        print(f"{'Token':<15} {'Probability':<15} {'Bar'}")
        print("-" * 50)
        for prob, idx in zip(top_probs, top_indices):
            token = tokenizer.decode([idx.item()])
            prob_val = prob.item()
            bar = '█' * int(prob_val * 50)
            print(f"{token:<15} {prob_val:>6.1%}          {bar}")
        
        # Sample from the distribution
        next_token_id = torch.multinomial(probs, num_samples=1)
        next_token = tokenizer.decode([next_token_id.item()])
        
        print(f"\n✨ Sampled token: \"{next_token}\" (ID: {next_token_id.item()})")
        
        # Add to sequence
        input_ids = torch.cat([input_ids, next_token_id.unsqueeze(0)], dim=1)
        generated_tokens.append(next_token)
        
        # Show current generated text
        current_text = prompt + "".join(generated_tokens)
        print(f"\n📝 Text so far: \"{current_text}\"")
        
        # Stop if we generate end-of-sequence token
        if next_token_id.item() == tokenizer.eos_token_id:
            print("\n🛑 Generated <EOS> token - stopping!")
            break
    
    print("\n" + "="*70)
    print("🎉 GENERATION COMPLETE!")
    print("="*70)
    final_text = prompt + "".join(generated_tokens)
    print(f"Final text: \"{final_text}\"")
    print("="*70)
    
    return final_text


# ============================================================================
# PART 5: MAIN DEMONSTRATION
# ============================================================================

def main():
    """
    Main function - demonstrates all concepts with examples.
    """
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*68 + "║")
    print("║" + "  GPT-2 TEXT GENERATION - EDUCATIONAL DEMONSTRATION".center(68) + "║")
    print("║" + "  Learning Transformers Through Hands-On Coding".center(68) + "║")
    print("║" + " "*68 + "║")
    print("╚" + "="*68 + "╝")
    print()
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Setup
    model, tokenizer = setup_model_and_tokenizer()
    
    # ========================================================================
    # DEMONSTRATION 1: Understanding Tokenization
    # ========================================================================
    
    print("\n" + "🔵"*35)
    print("DEMONSTRATION 1: TOKENIZATION")
    print("🔵"*35)
    
    demo_text = "The future of artificial intelligence is exciting!"
    demonstrate_tokenization(demo_text, tokenizer)
    
    input("\n⏸️  Press Enter to continue to text generation...\n")
    
    # ========================================================================
    # DEMONSTRATION 2: Simple Generation (Different Temperatures)
    # ========================================================================
    
    print("\n" + "🟢"*35)
    print("DEMONSTRATION 2: TEMPERATURE EFFECTS")
    print("🟢"*35)
    print("\nWe'll generate the same prompt with different temperatures")
    print("to see how randomness affects creativity!\n")
    
    prompt = "Once upon a time"
    
    print("\n" + "-"*70)
    print("🌡️  TEMPERATURE = 0.3 (Very focused, repetitive)")
    print("-"*70)
    generate_simple(model, tokenizer, prompt, max_new_tokens=30, temperature=0.3)
    
    print("\n" + "-"*70)
    print("🌡️  TEMPERATURE = 0.7 (Balanced)")
    print("-"*70)
    generate_simple(model, tokenizer, prompt, max_new_tokens=30, temperature=0.7)
    
    print("\n" + "-"*70)
    print("🌡️  TEMPERATURE = 1.2 (More creative, risky)")
    print("-"*70)
    generate_simple(model, tokenizer, prompt, max_new_tokens=30, temperature=1.2)
    
    input("\n⏸️  Press Enter to see step-by-step generation...\n")
    
    # ========================================================================
    # DEMONSTRATION 3: Step-by-Step Generation
    # ========================================================================
    
    print("\n" + "🟡"*35)
    print("DEMONSTRATION 3: STEP-BY-STEP GENERATION")
    print("🟡"*35)
    print("\nNow you'll see EXACTLY what happens at each step!")
    print("This is how transformers really work under the hood.\n")
    
    prompt = "To build an AI, we need"
    generate_step_by_step(model, tokenizer, prompt, max_new_tokens=15, temperature=0.7)
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    
    print("\n\n" + "="*70)
    print("🎓 LEARNING SUMMARY")
    print("="*70)
    print("""
What You Just Saw:

1. ✅ TOKENIZATION (BPE)
   - Text broken into subword units
   - Handles unknown words by breaking into known pieces
   - Ġ symbol indicates space before token

2. ✅ EMBEDDINGS
   - Each token ID → 768-dimensional vector
   - Vectors learned during training to capture meaning

3. ✅ SELF-ATTENTION (inside model)
   - 12 layers × 12 heads = 144 attention mechanisms!
   - Each token attends to all previous tokens
   - Learns what words relate to what

4. ✅ AUTOREGRESSIVE GENERATION
   - Generates one token at a time
   - Each new token based on all previous tokens
   - Uses masked attention (can't peek ahead)

5. ✅ SOFTMAX & SAMPLING
   - Logits → probabilities via softmax
   - Temperature controls randomness
   - Sample from distribution to get next token

🚀 NEXT STEPS FOR LEARNING:
1. Try different prompts and temperatures
2. Read the model architecture code (model.config)
3. Experiment with other models (GPT-2 medium, GPT-2 large)
4. Learn about fine-tuning transformers
5. Build your own tokenizer from scratch

📚 KEY INSIGHT:
GPT-2 is just a DECODER-ONLY transformer. It doesn't need an encoder
because it's not translating - just continuing text! Everything you
learned about attention, embeddings, and positional encoding applies here.
    """)
    print("="*70)
    print("\n🎉 Congratulations! You've seen transformers in action! 🎉\n")


if __name__ == "__main__":
    main()