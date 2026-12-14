import numpy as np
import torch, torch.nn

def get_features(waveform, Fs):
    '''
    Get features from a waveform.
    @params:
    waveform (numpy array) - the waveform
    Fs (scalar) - sampling frequency.

    @return:
    features (NFRAMES,NFEATS) - numpy array of feature vectors:
        Pre-emphasize the signal, then compute the spectrogram with a 4ms frame length and 2ms step,
        then keep only the low-frequency half (the non-aliased half).
    labels (NFRAMES) - numpy array of labels (integers):
        Calculate VAD with a 25ms window and 10ms skip. Find start time and end time of each segment.
        Then give every non-silent segment a different label.  Repeat each label five times.
    '''
    # Features: pre-emphasis, then spectrogram (4ms length, 2ms step), low-frequency half
    emphasized = np.append(waveform[0], waveform[1:] - 0.95*waveform[:-1])
    N = int(0.004 * Fs)
    feat_step = int(0.002 * Fs)
    num_frames = int((len(emphasized) - N) / feat_step) + 1
    frames = np.zeros((num_frames, N))
    for m in range(num_frames):
        frames[m, :] = emphasized[m*feat_step : m*feat_step + N]
    features = np.abs(np.fft.fft(frames, axis=1))[:, :int(N/2)]

    # Labels: VAD with 25ms window and 10ms skip
    frame_length = int(0.025 * Fs)
    vad_step = int(0.01 * Fs)
    num_vad_frames = int((len(waveform) - frame_length) / vad_step) + 1
    energy = np.zeros(num_vad_frames)
    for m in range(num_vad_frames):
        energy[m] = np.sum(waveform[m*vad_step : m*vad_step + frame_length]**2)
    voiced = energy > 0.1 * np.max(energy)
    segments = []
    m = 0
    while m < num_vad_frames:
        if voiced[m]:
            start = m
            while m < num_vad_frames and voiced[m]:
                m += 1
            segments.append((start*vad_step, (m-1)*vad_step + frame_length))
        else:
            m += 1
    # Label 0 = silence; non-silent segments get labels 1,2,3,...
    # Each 10ms VAD frame label is repeated five times to align with the 2ms feature frames.
    labels = np.zeros(num_frames, dtype=int)
    for i, (seg_start, seg_end) in enumerate(segments):
        first_feat = 5 * (seg_start // vad_step)
        last_feat = min(5 * ((seg_end - frame_length) // vad_step) + 5, num_frames)
        labels[first_feat:last_feat] = i + 1
    return features, labels

def train_neuralnet(features, labels, iterations):
    '''
    @param:
    features (NFRAMES,NFEATS) - numpy array of feature vectors
    labels (NFRAMES) - numpy array of labels (integers)
    iterations (scalar) - number of iterations of training

    @return:
    model - a neural net model created in pytorch, and trained using the provided data
    lossvalues (numpy array, length=iterations) - the loss value achieved on each iteration of training

    The model is Sequential(LayerNorm, Linear),
    input dimension = NFEATS = number of columns in "features",
    output dimension = 1 + max(labels)
    The lossvalues are computed using a CrossEntropy loss.
    '''
    X = torch.tensor(features, dtype=torch.float32)
    Y = torch.tensor(labels, dtype=torch.long)
    nfeats = features.shape[1]
    nclasses = int(np.max(labels)) + 1
    model = torch.nn.Sequential(
        torch.nn.LayerNorm(nfeats),
        torch.nn.Linear(nfeats, nclasses)
    )
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    lossvalues = np.zeros(iterations)
    for it in range(iterations):
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, Y)
        loss.backward()
        optimizer.step()
        lossvalues[it] = loss.item()
    return model, lossvalues

def test_neuralnet(model, features):
    '''
    @param:
    model - a neural net model created in pytorch, and trained
    features (NFRAMES, NFEATS) - numpy array
    @return:
    probabilities (NFRAMES, NLABELS) - model output, transformed by softmax, detach().numpy().
    '''
    X = torch.tensor(features, dtype=torch.float32)
    with torch.no_grad():
        probabilities = torch.softmax(model(X), dim=1).detach().numpy()
    return probabilities
