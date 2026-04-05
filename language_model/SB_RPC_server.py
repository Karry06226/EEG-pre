# step3_server.py
import zmq
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from modelscope import snapshot_download
import logging
import numpy as np
# set up logging
logging.basicConfig(format='%(asctime)s %(levelname)s: %(message)s',level=logging.INFO)
# function for initializing the OPT model and tokenizer
def build_spikingbrain(
        model_id="Abel2076/SpikingBrain-7B-W8ASpike",
        cache_dir=None,
        device="cuda:1" if torch.cuda.is_available() else "cpu",
        dtype=torch.bfloat16,
    ):
    """
    Load a SpikingBrain LLM model from ModelScope via snapshot_download,
    then load using HuggingFace's AutoModelForCausalLM.

    This function is a drop-in replacement for build_opt().
    """

    # -------------------------------------------------------
    # 1) Download from ModelScope (cached after first time)
    # -------------------------------------------------------
    print(f"📥 Downloading model from ModelScope: {model_id}")

    model_dir = snapshot_download(
        model_id,
        cache_dir=cache_dir
    )

    print(f"📁 Model downloaded / located at: {model_dir}")

    # -------------------------------------------------------
    # 2) Load tokenizer
    # -------------------------------------------------------
    print("🚀 Loading tokenizer...")
    # 模型路径

# 加载模型和分词器
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, device_map=None, trust_remote_code=True)
    model.to(device)
    model.generation_config = GenerationConfig.from_pretrained(model_dir)
    # tokenizer = AutoTokenizer.from_pretrained(
    #     model_dir,
    #     trust_remote_code=True,
    #     padding_side="left",
    #     truncation_side="left"
    # )

    # ensure pad token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("✅ Tokenizer ready.")

    # -------------------------------------------------------
    # 3) Load model
    # -------------------------------------------------------
    print("🚀 Loading model... (may take a while for large models)")

    # model = AutoModelForCausalLM.from_pretrained(
    #     model_dir,
    #     trust_remote_code=True,
    #     torch_dtype=dtype,
    #     device_map="auto" if device != "cpu" else None,
    # )

    if device == "cpu":
        model = model.to("cpu")
    else:
        # device_map="auto" already places the model across available GPUs
        pass

    model.eval()
    print("✅ Model ready.")

    return model, tokenizer


# function for rescoring hypotheses with the GPT-2 model
@torch.inference_mode()
def rescore_with_gpt2(
        model,
        tokenizer,
        device,
        hypotheses,
        length_penalty
    ):

    # set model to evaluation mode
    model.eval()

    inputs = tokenizer(hypotheses, return_tensors='pt', padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    outputs = model(**inputs)
    # compute log-probabilities
    log_probs = torch.nn.functional.log_softmax(outputs.logits.float(), dim=-1)
    log_probs = log_probs.cpu().numpy()
    # log_probs = torch.nn.functional.log_softmax(outputs.logits, dim=-1)
    # log_probs = log_probs.cpu().numpy()

    input_ids = inputs['input_ids'].cpu().numpy()
    attention_mask = inputs['attention_mask'].cpu().numpy()
    batch_size, seq_len, _ = log_probs.shape

    scores = []
    for i in range(batch_size):
        n_tokens = int(attention_mask[i].sum())
        # sum log-probs of each token given the previous context
        score = sum(
            log_probs[i, t-1, input_ids[i, t]]
            for t in range(1, n_tokens)
        )
        scores.append(score - n_tokens * length_penalty)

    return scores


# function for decoding with the GPT-2 model
def gpt2_lm_decode(
        model,
        tokenizer,
        device,
        nbest,
        acoustic_scale,
        length_penalty,
        alpha,
        returnConfidence=False,
        current_context_str=None,
    ):

    hypotheses = []
    acousticScores = []
    oldLMScores = []

    for out in nbest:

        # get the candidate sentence (hypothesis)
        hyp = out[0].strip()
        if len(hyp) == 0:
            continue

        # add context to the front of each sentence
        if current_context_str is not None and len(current_context_str.split()) > 0:
            hyp = current_context_str + ' ' + hyp
        
        hyp = hyp.replace('>', '')
        hyp = hyp.replace('  ', ' ')
        hyp = hyp.replace(' ,', ',')
        hyp = hyp.replace(' .', '.')
        hyp = hyp.replace(' ?', '?')
        hypotheses.append(hyp)
        acousticScores.append(out[1])
        oldLMScores.append(out[2])

    if len(hypotheses) == 0:
        logging.error('In g2p_lm_decode, len(hypotheses) == 0')
        return ("", []) if not returnConfidence else ("", [], 0.)
    
    # convert to numpy arrays
    acousticScores = np.array(acousticScores)
    oldLMScores = np.array(oldLMScores)
    newLMScores = np.array(rescore_with_gpt2(model, tokenizer, device, hypotheses, length_penalty))

    # get new LM scores from LLM
    # try:
    #     # first, try to rescore all at once
    #     newLMScores = np.array(rescore_with_gpt2(model, tokenizer, device, hypotheses, length_penalty))

    # except Exception as e:
    #     logging.error(f'Error during OPT rescore: {e}')

    #     try:
    #         # if that fails, try to rescore in batches (to avoid VRAM issues)
    #         newLMScores = []
    #         for i in range(0, len(hypotheses), int(np.ceil(len(hypotheses)/5))):
    #             newLMScores.extend(rescore_with_gpt2(model, tokenizer, device, hypotheses[i:i+int(np.ceil(len(hypotheses)/5))], length_penalty))
    #         newLMScores = np.array(newLMScores)

    #     except Exception as e:
    #         logging.error(f'Error during OPT rescore: {e}')
    #         newLMScores = np.zeros(len(hypotheses))

    # remove context from start of each sentence
    if current_context_str is not None and len(current_context_str.split()) > 0:
        hypotheses = [h[(len(current_context_str)+1):] for h in hypotheses]

    # calculate total scores
    totalScores = (acoustic_scale * acousticScores) + ((1 - alpha) * oldLMScores) + (alpha * newLMScores)

    # get the best hypothesis
    maxIdx = np.argmax(totalScores)
    bestHyp = hypotheses[maxIdx]

    # create nbest output
    nbest_out = []
    min_len = np.min((len(nbest), len(newLMScores), len(totalScores)))
    for i in range(min_len):
        nbest_out.append(';'.join(map(str,[nbest[i][0], nbest[i][1], nbest[i][2], newLMScores[i], totalScores[i]])))

    # return
    if not returnConfidence:
        return bestHyp, nbest_out
    else:
        totalScores = totalScores - np.max(totalScores)
        probs = np.exp(totalScores)
        return bestHyp, nbest_out, probs[maxIdx] / np.sum(probs)

# main function
def main():
    device=torch.device(f"cuda:1" if torch.cuda.is_available() else "cpu")
    model, tokenizer = build_spikingbrain(
            cache_dir=None,
            device=torch.device(f"cuda:1" if torch.cuda.is_available() else "cpu"),
        )
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind("tcp://*:5557")

    print("LLM rescoring server listening on port 5557")

    while True:
        message = socket.recv_json()
        nbest_out = message["nbest_out"]
        acoustic_scale = message["acoustic_scale"]
        alpha = message["alpha"]
        current_context_str = message["current_context_str"]
        returnConfidence = message["returnConfidence"]
        length_penalty = message["length_penalty"]

        out = gpt2_lm_decode(
            model,
            tokenizer,
            device,
            nbest_out,
            acoustic_scale,
            alpha = alpha,
            length_penalty = length_penalty,
            current_context_str = current_context_str,
            returnConfidence = returnConfidence,
        )
        if returnConfidence:
            socket.send_json({"decoded_final": out[0], "nbest_redis": out[1], "confidences":out[2]})
        else:
            socket.send_json({"decoded_final": out[0], "nbest_redis": out[1], "confidences":None})


if __name__ == "__main__":
    main()