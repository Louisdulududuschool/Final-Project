import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np


def create_target_image(size=32):
    img = torch.zeros(3, size, size)
    img[2, :, :] = 1.0
    
    center = size // 2
    thickness = size // 6
    start = center - thickness // 2
    end = center + thickness // 2
    
    img[0, :, start:end] = 1.0
    img[1, :, start:end] = 0.0
    img[2, :, start:end] = 0.0
    
    img[0, start:end, :] = 1.0
    img[1, start:end, :] = 0.0
    img[2, start:end, :] = 0.0
    
    return img

IMAGE_SIZE = 32
target_concept = create_target_image(IMAGE_SIZE)

class LearnerNPC(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.mental_image = nn.Parameter(torch.rand(3, size, size)) 

    def forward(self):
        return self.mental_image

student = LearnerNPC(IMAGE_SIZE)

optimizer = optim.Adam(student.parameters(), lr=0.05)
criterion = nn.MSELoss()

loss_history = []
snapshots = []

print("\n--- 開始圖像認知同步 ---")
epochs = 200

snapshots.append(student.mental_image.detach().clone())

for round in range(epochs):
    guess = student()
    
    loss = criterion(guess, target_concept)
    
    loss_history.append(loss.item())
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if round % 50 == 0:
        print(f"Round {round}: Loss = {loss.item():.6f}")
        snapshots.append(student.mental_image.detach().clone())

snapshots.append(student.mental_image.detach().clone())
print(f"Round {epochs}: Loss = {loss.item():.6f}")

def tensor_to_img(tensor):
    img = tensor.permute(1, 2, 0).numpy()
    return np.clip(img, 0, 1)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(loss_history)
plt.title('Learning Curve (Loss)')
plt.xlabel('Interaction Rounds')
plt.ylabel('Pixel MSE Loss')

plt.subplot(1, 2, 2)
plt.axis('off')
plt.title('Target Image (Teacher)')
plt.imshow(tensor_to_img(target_concept))

plt.figure(figsize=(12, 3))
titles = ['Initial Guess', 'Round 50', 'Round 100', 'Round 150', 'Final Result']
display_indices = [0, 1, 2, 3, -1] 

for i, idx in enumerate(display_indices):
    if idx < len(snapshots):
        plt.subplot(1, 5, i+1)
        plt.imshow(tensor_to_img(snapshots[idx]))
        plt.title(titles[i])
        plt.axis('off')

plt.tight_layout()
plt.show()