import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load EEG data
file_path = "preprocssed/set"
raw = mne.io.read_raw_eeglab(file_path, preload=True)

print(raw.info)

# Step 1: Bandpass Filtering (1-50 Hz)
raw.filter(l_freq=1.0, h_freq=50.0)

# Step 2: Handle Missing Channel Names
if any(ch is None for ch in raw.ch_names):
    print("Warning: Some channels are missing names. Assigning generic names.")
    raw.rename_channels({ch: f"EEG_{i}" for i, ch in enumerate(raw.ch_names)})

# Step 3: Re-referencing (Average Reference)
raw.set_eeg_reference('average')

# Step 4: ICA for Artifact Removal
ica = mne.preprocessing.ICA(n_components=20, random_state=42)
ica.fit(raw)

# Plot ICA components (interactive)
ica.plot_components()

# Manual exclusion (adjust based on plot)
bad_components = []  # e.g., [0, 1]
ica.exclude = bad_components
raw = ica.apply(raw)

# Step 5: Epoching
events, event_id = mne.events_from_annotations(raw)
epochs = mne.Epochs(raw, events, event_id=event_id, tmin=-0.2, tmax=0.8, baseline=(None, 0), preload=True)

# Step 6: Save Preprocessed Data
preprocessed_file = "preprocessed_eeg.fif"
epochs.save(preprocessed_file, overwrite=True)
print(f"Preprocessed data saved as: {preprocessed_file}")

df = epochs.to_data_frame()
df.to_csv("preprocessed_eeg.csv", index=False)
print("EEG data saved as CSV.")

# Step 7: Visualizations

# 1. Raw EEG signal
raw.plot(title="Raw EEG Signals After Preprocessing")

# 2. Power Spectral Density (PSD)
epochs.plot_psd(fmin=0, fmax=60, average=True)

# 3. Epoch image plot (mean of all EEG channels)
epochs.plot_image(picks='eeg', combine='mean', title="ERP Image (Mean)")

# 4. ERP Average Plot
evoked = epochs.average()
evoked.plot(title="Average ERP Across Epochs")

# 5. Topomap of ERP at 200ms (adjust as needed)
evoked.plot_topomap(times=0.2, title='Topomap at 200ms')

# 6. Heatmap of channel-wise signal variance
var_df = df.groupby('channel')['eeg'].var().reset_index()
plt.figure(figsize=(8, 4))
sns.barplot(x='channel', y='eeg', data=var_df)
plt.xticks(rotation=90)
plt.title('Variance of EEG Signal by Channel')
plt.ylabel('Variance')
plt.tight_layout()
plt.show()

print("Preprocessing and visualization complete!")
