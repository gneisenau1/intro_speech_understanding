import numpy as np

def VAD(waveform, Fs):
    '''
    Extract the segments that have energy greater than 10% of maximum.
    Calculate the energy in frames that have 25ms frame length and 10ms frame step.
    
    @params:
    waveform (np.ndarray(N)) - the waveform
    Fs (scalar) - sampling rate
    
    @returns:
    segments (list of arrays) - list of the waveform segments where energy is 
       greater than 10% of maximum energy
    '''
    frame_length = int(0.025 * Fs)
    step = int(0.01 * Fs)
    num_frames = int((len(waveform) - frame_length) / step) + 1
    energy = np.zeros(num_frames)
    for m in range(num_frames):
        frame = waveform[m*step : m*step + frame_length]
        energy[m] = np.sum(frame**2)
    voiced = energy > 0.1 * np.max(energy)
    segments = []
    m = 0
    while m < num_frames:
        if voiced[m]:
            start = m
            while m < num_frames and voiced[m]:
                m += 1
            end = m  # index of first unvoiced frame
            segments.append(waveform[start*step : (end-1)*step + frame_length])
        else:
            m += 1
    return segments

def segments_to_models(segments, Fs):
    '''
    Create a model spectrum from each segment:
    Pre-emphasize each segment, then calculate its spectrogram with 4ms frame length and 2ms step,
    then keep only the low-frequency half of each spectrum, then average the low-frequency spectra
    to make the model.
    
    @params:
    segments (list of arrays) - waveform segments that contain speech
    Fs (scalar) - sampling rate
    
    @returns:
    models (list of arrays) - average log spectra of pre-emphasized waveform segments
    '''
    N = int(0.004 * Fs)      # 4ms frame length
    step = int(0.002 * Fs)   # 2ms step
    models = []
    for segment in segments:
        # Pre-emphasis: y[n] = x[n] - 0.95*x[n-1]
        emphasized = np.append(segment[0], segment[1:] - 0.95*segment[:-1])
        num_frames = int((len(emphasized) - N) / step) + 1
        frames = np.zeros((num_frames, N))
        for m in range(num_frames):
            frames[m, :] = emphasized[m*step : m*step + N]
        mstft = np.abs(np.fft.fft(frames, axis=1))
        lowfreq = mstft[:, :int(N/2)]  # keep only the low-frequency half
        logspectra = 20 * np.log10(np.maximum(lowfreq, 1e-10))
        models.append(np.mean(logspectra, axis=0))
    return models

def recognize_speech(testspeech, Fs, models, labels):
    '''
    Chop the testspeech into segments using VAD, convert it to models using segments_to_models,
    then compare each test segment to each model using cosine similarity,
    and output the label of the most similar model to each test segment.
    
    @params:
    testspeech (array) - test waveform
    Fs (scalar) - sampling rate
    models (list of Y arrays) - list of model spectra
    labels (list of Y strings) - one label for each model
    
    @returns:
    sims (Y-by-K array) - cosine similarity of each model to each test segment
    test_outputs (list of strings) - recognized label of each test segment
    '''
    segments = VAD(testspeech, Fs)
    test_models = segments_to_models(segments, Fs)
    Y = len(models)
    K = len(test_models)
    sims = np.zeros((Y, K))
    for y in range(Y):
        for k in range(K):
            sims[y, k] = np.dot(models[y], test_models[k]) / (np.linalg.norm(models[y]) * np.linalg.norm(test_models[k]))
    test_outputs = [labels[int(np.argmax(sims[:, k]))] for k in range(K)]
    return sims, test_outputs
