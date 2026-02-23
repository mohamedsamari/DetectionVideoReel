import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5,0.5,0.5],
        std=[0.5,0.5,0.5]
    )
])


train_dataset = datasets.ImageFolder("processed_data/train", transform=transform)
validation_dataset = datasets.ImageFolder("processed_data/validation", transform=transform)
test_dataset = datasets.ImageFolder("processed_data/test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
validation_loader = DataLoader(validation_dataset, batch_size=16)
test_loader = DataLoader(test_dataset, batch_size=16)

print("Classes detectees:", train_dataset.classes)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device utilisé :", device)

 
# MODEL
 
model = models.resnet18(pretrained=True)

# freeze tout
for param in model.parameters():
    param.requires_grad = False

# nouvelle tête
model.fc = nn.Linear(model.fc.in_features, 2)

# fine-tuning partiel
for param in model.layer4.parameters():
    param.requires_grad = True

for param in model.fc.parameters():
    param.requires_grad = True

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)


# TRAINING LOOP
 
num_epochs = 15

for epoch in range(num_epochs):

    # TRAIN  
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        correct_train += (predicted == labels).sum().item()
        total_train += labels.size(0)

    train_loss = running_loss / len(train_loader)
    train_accuracy = correct_train / total_train

    #  VALIDATION  
    model.eval()
    val_loss = 0.0
    correct_val = 0
    total_val = 0

    with torch.no_grad():
        for images, labels in validation_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            correct_val += (predicted == labels).sum().item()
            total_val += labels.size(0)

    val_loss = val_loss / len(validation_loader)
    val_accuracy = correct_val / total_val

    print(f"\nEpoch [{epoch+1}/{num_epochs}]")
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy:.4f}")
    print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_accuracy:.4f}")

 
# TESTING
 
model.eval()
all_probs = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        probs = F.softmax(outputs, dim=1)

        fake_probs = probs[:, 0]

        all_probs.extend(fake_probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# THRESHOLDING 
threshold_balanced = 0.5
preds_balanced = [0 if p > threshold_balanced else 1 for p in all_probs]

threshold_high = 0.3
preds_high = [0 if p > threshold_high else 1 for p in all_probs]

# METRICS
accuracy_balanced = accuracy_score(all_labels, preds_balanced)
precision_balanced = precision_score(all_labels, preds_balanced, pos_label=0)
recall_balanced = recall_score(all_labels, preds_balanced, pos_label=0)
f1_balanced = f1_score(all_labels, preds_balanced, pos_label=0)

accuracy_high = accuracy_score(all_labels, preds_high)
precision_high = precision_score(all_labels, preds_high, pos_label=0)
recall_high = recall_score(all_labels, preds_high, pos_label=0)
f1_high = f1_score(all_labels, preds_high, pos_label=0)

print("\nMODE BALANCED (Threshold = 0.5)")
print("Accuracy:", accuracy_balanced)
print("Precision:", precision_balanced)
print("Recall:", recall_balanced)
print("F1:", f1_balanced)

print("\nMODE HIGH SECURITY (Threshold = 0.3)")
print("Accuracy:", accuracy_high)
print("Precision:", precision_high)
print("Recall:", recall_high)
print("F1:", f1_high)

# save model
torch.save({
    "model_state_dict": model.state_dict(),
    "class_names": train_dataset.classes
}, "model.pth")

print("Modèle sauvegardé avec succès.")