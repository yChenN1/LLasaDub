import sys
import torch
import numpy as np
import soundfile as sf
 
sys.path.append('/home/u5ge/yuncy.u5ge/code/LLaSA_training/xcodec2')
from vq_process import extract_vq_code, reconstruct_from_vq_code



wav, sr = sf.read("/home/u5ge/yuncy.u5ge/code/LLaSA_training/reconstructed.wav")   
wav_tensor = torch.from_numpy(wav).float().unsqueeze(0)  # Shape: (1, T)

__import__('ipdb').set_trace()

with torch.no_grad():
   # Only 16khz speech
   # Only supports single input. For batch inference, please refer to the link below.
    vq_code = extract_vq_code(wav.astype(np.float64))
    print("Code:", vq_code)  

    recon_wav = reconstruct_from_vq_code(vq_code).cpu()       # Shape: (1, 1, T')

 
sf.write("reconstructed.wav", recon_wav[0, 0, :].numpy(), sr)
print("Done! Check reconstructed.wav")