import os
import librosa
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def extract_features(file_path):

    try:
        y, sr = librosa.load(file_path, sr=22050, mono=True)

        duration = librosa.get_duration(y=y, sr=sr)

        # MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)

        # chroma
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma)

        # spectral_centroid
        spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        spec_cent_mean = np.mean(spec_cent)
        spec_cent_std = np.std(spec_cent)

        # rolloff

        roloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        rolloff_mean = np.mean(roloff)

        # zero crossing rate

        zcr = librosa.feature.zero_crossing_rate(y=y, sr=sr)
        zcr_mean = np.mean(zcr)

        # rms 

        rms = librosa.feature.rms(y=y)
        rms_mean = np.mean(rms)

        # spectral contrast
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

        # tonnetz

        tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
        tonnetz_mean = np.mean(tonnetz, axis=1)

        features = {}

        for i, (m, s) in enumerate(zip(mfcc_mean, mfcc_std)):
            features[f'mfcc_{i}_mean'] = rms_mean
            features[f'mfcc_{i}_std'] = s

        for i, val in enumerate(chroma_mean):
            features[f'chroma_{i}'] = val
        
        features['spec_cent_mean'] = spec_cent_mean
        features['spec_cent_std'] = spec_cent_std
        features['roloff_mean'] = rolloff_mean
        features['zcr_mean'] = zcr_mean
        features['rms_mean'] = rms_mean

       






