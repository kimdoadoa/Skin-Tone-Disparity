import os
import numpy as np
from PIL import Image
import natsort
from torch.utils.data import Dataset
from torchvision import transforms as T

EXTENSION = ['.png']


class Dataset(Dataset):
    def __init__(self, opt, log, mode):
        super().__init__()
        self.mode = mode
        self.dataset_dir = opt.dataset_dir / self.mode
        self.src = opt.src
        self.trg = opt.trg
        self.image_size = opt.image_size

        self.src_fnames = {
            os.path.relpath(os.path.join(root, fname), start=self.dataset_dir / opt.src)
            for root, _dirs, files in os.walk(self.dataset_dir / opt.src)
            for fname in files
        }
        self.src_image_fnames = natsort.natsorted(
            fname for fname in self.src_fnames if self._file_ext(fname) in EXTENSION
        )
        if len(self.src_image_fnames) == 0:
            raise IOError('No source image files found in the specified path')
        log.info(f"[Dataset] Built dataset {self.dataset_dir}, size={len(self.src_image_fnames)}!")
        
        self.trg_fnames = {
            os.path.relpath(os.path.join(root, fname), start=self.dataset_dir / opt.trg)
            for root, _dirs, files in os.walk(self.dataset_dir / opt.trg)
            for fname in files
        }
        self.trg_image_fnames = natsort.natsorted(
            fname for fname in self.trg_fnames if self._file_ext(fname) in EXTENSION
        )
        if len(self.trg_image_fnames) == 0:
            raise IOError('No target image files found in the specified path')
        log.info(f"[Dataset] Built dataset {self.dataset_dir}, size={len(self.trg_image_fnames)}!")
        

        if mode == 'train':
            self.transform = T.Compose([
                # T.Resize(image_size), # 기존 i2sb 코드
                T.RandomCrop(self.image_size),
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),  # Convert to [0, 1]
                T.Lambda(lambda t: (t * 2) - 1)  # Convert [0, 1] to [-1, 1]
            ])
        if mode == 'valid' or 'test':
            self.transform = T.Compose([
                # T.Resize(image_size), # 기존 i2sb 코드
                T.RandomCrop(self.image_size),
                # T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),  # Convert to [0, 1]
                T.Lambda(lambda t: (t * 2) - 1)  # Convert [0, 1] to [-1, 1]
            ])
        
    @staticmethod
    def _file_ext(fname):
        return os.path.splitext(fname)[1].lower()
    
    def _open_file(self, domain, fname):
        return open(os.path.join(self.dataset_dir, domain, fname), 'rb')

    def __len__(self):
        return len(self.src_image_fnames)

    def __getitem__(self, index):
        # print(f"index :{index}")
        src_fname = self.src_image_fnames[index]
        trg_fname = self.trg_image_fnames[index] 

        with self._open_file(self.src, src_fname) as f:
            if self._file_ext(src_fname) == '.png':
                src_img = Image.open(f).convert('RGB')

        with self._open_file(self.trg, trg_fname) as f:
            if self._file_ext(trg_fname) == '.png':
                trg_img = Image.open(f).convert('RGB')

        
        corrupt_img = self.transform(src_img)
        clean_img = self.transform(trg_img)

        return clean_img, corrupt_img, src_fname