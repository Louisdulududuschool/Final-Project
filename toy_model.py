import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

target_concept = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)

class LearnerNPC(nn.Module):
    def __init__(self):
        super().__init__()
        self.mental_image = nn.Parameter(torch.rand(3)) 

    def forward(self):
        return self.mental_image

student = LearnerNPC()
print(f"導師的目標顏色 (Target): {target_concept.numpy()}")
print(f"學生初始的猜測 (Initial): {student.mental_image.detach().numpy()}")

optimizer = optim.SGD(student.parameters(), lr=0.1)

criterion = nn.MSELoss()

loss_history = []
guess_history = []

print("\n--- 開始互動學習 ---")
for round in range(100):
    guess = student()
    
    loss = criterion(guess, target_concept)
    
    loss_history.append(loss.item())
    guess_history.append(guess.detach().clone().numpy())
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if round % 10 == 0:
        print(f"Round {round}: Loss = {loss.item():.6f}, Guess = {guess.detach().numpy()}")

final_guess = student.mental_image.detach().numpy()
print(f"\n最終結果 (Round 50): {final_guess}")
print(f"目標數值: {target_concept.numpy()}")