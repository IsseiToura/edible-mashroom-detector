import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

class Classifier(nn.Module):
    """
    Define your lightweight CNN model here (< 1M parameters).
    """
    def __init__(self, num_classes=10):
        super().__init__()
        # Conv block 1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        # Conv block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        # Conv block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Global average pooling + fully connected
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        # Block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)   # 224 -> 112
        # Block 2
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)   # 112 -> 56
        # Block 3
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)   # 56 -> 28

        # Global average pooling
        x = self.gap(x)          # (batch, 128, 1, 1)

        # Flatten
        x = torch.flatten(x, 1)
        # Fully connected
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class MyClassifier():
    ''' 
    Myclassifier wrapper for the best lightweight model. 
    Do not change the class name. Do not change any of the existing function names.
    '''
    
    def __init__(self):
        self.class_labels = [
            'edible_1',
            'edible_2',
            'edible_3',
            'edible_4',
            'edible_5',
            'poisonous_1',
            'poisonous_2',
            'poisonous_3',
            'poisonous_4',
            'poisonous_5'
        ]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier = None
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        
    def setup(self, f_load=True):
        ''' Initialise model and load weights '''
        self.classifier = Classifier(num_classes=10).to(self.device)
        self.model = self.classifier
        if f_load:
            try:
                self.classifier.load_state_dict(torch.load("task3_best.pth", map_location=self.device))
            except FileNotFoundError:
                pass
        self.model.eval()
            
    def test_image(self, image):
        ''' Predict the 10-class label of an input PIL image '''
        x = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.classifier(x)
            _, pred = torch.max(outputs, 1)
        return self.class_labels[pred.item()]
    
    def test_image_calibrated(self, image):
        ''' 
        Return True if mushroom is poisonous, False if edible 
        '''
        x = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.classifier(x)
            probs = torch.softmax(outputs, dim=1)
            edible_prob = probs[:, :5].sum().item()
            poison_prob = probs[:, 5:].sum().item()
        
        return True if poison_prob > edible_prob * 0.4 else False
 
 
 
        