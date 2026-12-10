import pickle
import numpy as np

path = "./data/iemocap/IEMOCAP_features.pkl"   # یا MELD_features_raw1.pkl
with open(path, "rb") as f:
    data = pickle.load(f, encoding="latin1")

print(type(data), len(data))

for i, item in enumerate(data):
    print(f"--- [{i}] {type(item).__name__}", end=" ")
    if isinstance(item, dict):
        k = next(iter(item))
        v = item[k]
        shape = np.array(v).shape if hasattr(v, "__len__") else None
        print(f"len={len(item)}, first key={k!r}, value shape={shape}")
    elif isinstance(item, (list, tuple)):
        print(f"len={len(item)}, first={str(item[0])[:80]}")
    else:
        print(item)
        
        
videoIDs, videoSpeakers, videoLabels, videoText, videoAudio, videoVisual, videoSentence, trainVid, testVid = data

k = trainVid[0]
print("conversation:", k)
print("utterance ids:", videoIDs[k][:3])
print("speakers:", videoSpeakers[k][:6])
print("labels:", videoLabels[k][:6])
print("sentences:", videoSentence[k][:2])
print("text/audio/visual:", np.array(videoText[k]).shape, np.array(videoAudio[k]).shape, np.array(videoVisual[k]).shape)