# rfdetr/datasets/training_frames.py

import os
import json
import collections.abc
import numpy as np
import imageio
import lmdb

class TrainingFrames(collections.abc.Sequence):
    # This __init__ method is the corrected part.
    # It now accepts 'image_folder_path' as the second argument.
    def __init__(self, video_id, image_folder_path):
        """
        Modified to take the root path to the 'images' directory.
        """
        self.video_id = video_id
        # The path now points to the specific video's LMDB directory
        self.lmdb_path = os.path.join(image_folder_path, video_id)
        
        # Initialize attributes to prevent the AttributeError
        self.lmdb_env, self.lmdb_txn = None, None

        # Assertions to ensure files exist
        frames_json_path = os.path.join(self.lmdb_path, 'frames.json')
        data_mdb_path = os.path.join(self.lmdb_path, 'data.mdb')
        
        if not os.path.exists(frames_json_path):
            raise FileNotFoundError(f"frames.json not found in: {self.lmdb_path}")
        if not os.path.exists(data_mdb_path):
            raise FileNotFoundError(f"LMDB database (data.mdb) not found in: {self.lmdb_path}")

        with open(frames_json_path, 'r') as fp:
            self.meta = json.load(fp)
            
        self.ifilelist = self.meta['ifilelist']

    def __del__(self):
        if self.lmdb_env is not None:
            self.lmdb_env.close()

    def __len__(self):
        return len(self.ifilelist)

    def __getitem__(self, index):
        if self.lmdb_txn is None:
            self.lmdb_env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
            self.lmdb_txn = self.lmdb_env.begin(write=False)
            
        fn, frame_id = self.ifilelist[index], int(self.ifilelist[index].split('.')[0])
        jpeg_bytes = self.lmdb_txn.get(fn.encode(self.meta['encoding']))
        im = imageio.imread(jpeg_bytes, format='JPEG')
        return np.array(im), frame_id, fn, index

    def __repr__(self):
        return f'TrainingFrames [video {self.video_id}] [{len(self)} frames]'
    def __iter__(self): self.iter_index = -1; return self
    def __next__(self):
        self.iter_index += 1
        if self.iter_index < len(self): return self[self.iter_index]
        else: raise StopIteration