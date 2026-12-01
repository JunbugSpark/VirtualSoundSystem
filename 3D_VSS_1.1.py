## Channels
## L / R    Azimuth +-30, Elevation 0
## Ls / Rs  Azimuth +-110, Elevation 0
## Lh / Rh    Azimuth +-30, Elevation 30-40
## Lsh / Rsh  Azimuth +-110, Elevation 30-40

import numpy as np          
import scipy.signal as signal    
import soundfile as sf              
import matplotlib.pyplot as plt   
import os                           
import sounddevice as sd          
from scipy.io import wavfile       
from scipy.signal import resample_poly
import math           

import zipfile              

script_dir = os.path.dirname(os.path.abspath(__file__))

##Locates the song and makes it an audio file (xsig)
fs, xsig = wavfile.read(os.path.join(script_dir,'4.0.4_Sample.wav'))
##Turns signal into an array
x = np.array(xsig)
x = x.astype(np.float32)

##Resample the sample into 48khz, because the sample is in 96khz
x = resample_poly(x, 48000, fs)
fs = 48000

##Normalize
x = x / np.max(np.abs(x))


##Multiple arrays for 8 channel input, in order
x_L = x[:, 0]
x_R = x[:, 1]
x_Ls = x[:, 2]
x_Rs = x[:, 3]
x_Lh = x[:, 4]
x_Rh = x[:, 5]
x_Lsh = x[:, 6]
x_Rsh = x[:, 7]

##Elevation and Azimuth input
elevation = 0
heightElevation = 40
pinna = "H"
azimuth_L = -30
azimuth_R = 30
azimuth_Ls = -110
azimuth_Rs = 110
azimuth_Lh = -32
azimuth_Rh = 32
azimuth_Lsh = -109
azimuth_Rsh = 109

##Temporary azimuth assignments which will be needed later in convolution
# tempAzimuthL = azimuthL
# tempAzimuthR = azimuthR

##Swaps the left Azimuth so that it encapsulates all 360 degrees
tempAzimuth_L = np.abs(azimuth_L)
tempAzimuth_Ls = np.abs(azimuth_Ls)
tempAzimuth_Lh = np.abs(azimuth_Lh)
tempAzimuth_Lsh = np.abs(azimuth_Lsh)

filename_L = f"elev{elevation}/{pinna}{elevation}e{tempAzimuth_L:03d}a.wav"
filename_R = f"elev{elevation}/{pinna}{elevation}e{azimuth_R:03d}a.wav"
filename_Ls = f"elev{elevation}/{pinna}{elevation}e{tempAzimuth_Ls:03d}a.wav"
filename_Rs = f"elev{elevation}/{pinna}{elevation}e{azimuth_Rs:03d}a.wav"
filename_Lh = f"elev{heightElevation}/{pinna}{heightElevation}e{tempAzimuth_Lh:03d}a.wav"
filename_Rh = f"elev{heightElevation}/{pinna}{heightElevation}e{azimuth_Rh:03d}a.wav"
filename_Lsh = f"elev{heightElevation}/{pinna}{heightElevation}e{tempAzimuth_Lsh:03d}a.wav"
filename_Rsh = f"elev{heightElevation}/{pinna}{heightElevation}e{azimuth_Rsh:03d}a.wav"


hfs, hsig_L = wavfile.read(os.path.join(script_dir, 'hrtf', filename_L))
hfs, hsig_R = wavfile.read(os.path.join(script_dir, 'hrtf', filename_R))
hfs, hsig_Ls = wavfile.read(os.path.join(script_dir, 'hrtf', filename_Ls))
hfs, hsig_Rs = wavfile.read(os.path.join(script_dir, 'hrtf', filename_Rs))
hfs, hsig_Lh = wavfile.read(os.path.join(script_dir, 'hrtf', filename_Lh))
hfs, hsig_Rh = wavfile.read(os.path.join(script_dir, 'hrtf', filename_Rh))
hfs, hsig_Lsh = wavfile.read(os.path.join(script_dir, 'hrtf', filename_Lsh))
hfs, hsig_Rsh = wavfile.read(os.path.join(script_dir, 'hrtf', filename_Rsh))

##makes sure the hrtf sample rate is correct, a failsafe
hsig_L = resample_poly(hsig_L, fs, hfs)
hsig_R = resample_poly(hsig_R, fs, hfs)
hsig_Ls = resample_poly(hsig_Ls, fs, hfs)
hsig_Rs = resample_poly(hsig_Rs, fs, hfs)
hsig_Lh = resample_poly(hsig_Lh, fs, hfs)
hsig_Rh = resample_poly(hsig_Rh, fs, hfs)
hsig_Lsh = resample_poly(hsig_Lsh, fs, hfs)
hsig_Rsh = resample_poly(hsig_Rsh, fs, hfs)



h_L = np.array(hsig_L)
h_R = np.array(hsig_R)
h_Ls = np.array(hsig_Ls)
h_Rs = np.array(hsig_Rs)
h_Lh = np.array(hsig_Lh)
h_Rh = np.array(hsig_Rh)
h_Lsh = np.array(hsig_Lsh)
h_Rsh = np.array(hsig_Rsh)

##Normalizing the HRTF signals
h_L = h_L.astype(np.float32)
h_L = h_L / np.max(np.abs(h_L))

h_R = h_R.astype(np.float32)
h_R = h_R / np.max(np.abs(h_R))

h_Ls = h_Ls.astype(np.float32)
h_Ls = h_Ls / np.max(np.abs(h_Ls))

h_Rs = h_Rs.astype(np.float32)
h_Rs = h_Rs / np.max(np.abs(h_Rs))

h_Lh = h_Lh.astype(np.float32)
h_Lh = h_Lh / np.max(np.abs(h_Lh))

h_Rh = h_Rh.astype(np.float32)
h_Rh = h_Rh / np.max(np.abs(h_Rh))

h_Lsh = h_Lsh.astype(np.float32)
h_Lsh = h_Lsh / np.max(np.abs(h_Lsh))

h_Rsh = h_Rsh.astype(np.float32)
h_Rsh = h_Rsh / np.max(np.abs(h_Rsh))

##Generate the hrtf signal for convoluting to each L and R channel
h_L_L = h_L[:, 1]
h_L_R = h_L[:, 0]
h_R_L = h_R[:, 0]
h_R_R = h_R[:, 1]
h_Ls_L = h_Ls[:, 1]
h_Ls_R = h_Ls[:, 0]
h_Rs_L = h_Rs[:, 0]
h_Rs_R = h_Rs[:, 1]
h_Lh_L = h_Lh[:, 1]
h_Lh_R = h_Lh[:, 0]
h_Rh_L = h_Rh[:, 0]
h_Rh_R = h_Rh[:, 1]
h_Lsh_L = h_Lsh[:, 1]
h_Lsh_R = h_Lsh[:, 0]
h_Rsh_L = h_Rsh[:, 0]
h_Rsh_R = h_Rsh[:, 1]

# if (tempAzimuthL < 0):
#   hL_left = hL[:, 1]
#   hL_right = hL[:, 0]
# if (tempAzimuthR < 0):
#   hR_left = hR[:, 1]
#   hR_right = hR[:, 0]

## At this point:
##  Input signal L is x_left, R is x_right. System signal L is h_left and R is h_right

##    Convolves input signal L against H left and H right
def left_convolve(chunkleft, chunkright, hrtf_L, hrtf_R):

  x_length = len(chunkleft)
  h_length = len(h_L_L)
  y_length = x_length + h_length - 1

  y = np.zeros(y_length)

  chunkSize = 1024
  index = 0
  
  for n in range(math.ceil(x_length / chunkSize)):
    
    leftOne = signal.fftconvolve(chunkleft, hrtf_L, mode='full')
    leftTwo = signal.fftconvolve(chunkright, hrtf_R, mode='full')
    leftProduct = leftOne + leftTwo

    y[index : index + len(leftProduct)] += leftProduct

    index = index + chunkSize

  return y


##    Convolves input signal R against H left and H right
def right_convolve(chunkleft, chunkright, hrtf_L, hrtf_R):
  x_length = len(chunkright)
  h_length = len(h_R_R)
  y_length = x_length + h_length - 1

  y = np.zeros(y_length)

  chunkSize = 1024
  index = 0
  
  for n in range(math.ceil(x_length / chunkSize)):

    rightOne = signal.fftconvolve(chunkleft, hrtf_L, mode='full')
    rightTwo = signal.fftconvolve(chunkright, hrtf_R, mode='full')
    rightProduct = rightOne + rightTwo

    y[index : index + len(rightProduct)] += rightProduct

    index = index + chunkSize

  return y





tail_left = np.zeros(len(h_L_L) - 1)
tail_right = np.zeros(len(h_R_R) - 1)

position = 0

##Callback Structure
def callbackmachine(outdata, frames, time, status):
  global position
  global tail_left
  global tail_right

  chunkleft = x_L[position : position + frames]
  chunkright = x_R[position : position + frames]

  left_out_one = left_convolve(x_L, x_R, h_L_L, h_R_L)
  left_out_two = left_convolve(x_Ls, x_Rs, h_Ls_L, h_Rs_L)
  left_out_three = left_convolve(x_Lh, x_Rh, h_Lh_L, h_Rh_L)
  left_out_four = left_convolve(x_Lsh, x_Rsh, h_Lsh_L, h_Rsh_L)
  left_out = left_out_one + left_out_two + left_out_three + left_out_four
  right_out_one = right_convolve(x_L, x_R, h_L_R, h_R_R)
  right_out_two = right_convolve(x_Ls, x_Rs, h_Ls_R, h_Rs_R)
  right_out_three = right_convolve(x_Lh, x_Rh, h_Lh_R, h_Rh_R)
  right_out_four = right_convolve(x_Lsh, x_Rsh, h_Lsh_R, h_Rsh_R)
  right_out = right_out_one + right_out_two + right_out_three + right_out_four

  outdata[:, 0] = left_out[: frames]
  outdata[: len(tail_left), 0] += tail_left
  outdata[:, 1] = right_out[: frames]
  outdata[: len(tail_right), 1] += tail_right

  tail_left = left_out[frames : len(left_out)]
  tail_right = right_out[frames : len(right_out)]  
  
  position += frames

with sd.OutputStream(samplerate = fs, blocksize = 512, channels = 2, callback = callbackmachine):
  duration = int(len(x) / fs * 1000)
  sd.sleep(duration)
