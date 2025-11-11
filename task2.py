import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path

class Classifier(nn.Module):
    """
    Define your best model here (ResNet34 fine-tuned for 10 classes).
    """
    def __init__(self, f_load=True, p=0.5):
        super().__init__()
        # load ResNet34
        self.model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        # self.model = models.resnet34(weights=None)
        num_ftrs = self.model.fc.in_features
        # replace fc with Linear
        self.model.fc = nn.Linear(num_ftrs, 10)  # 10 classes classification

        if f_load:
            # load trained parameters
            weights_path = Path(__file__).with_name("task2_resnet34_best.pth")
            checkpoint = torch.load(str(weights_path), map_location="cpu")
            self.model.load_state_dict(checkpoint)

    def forward(self, x):
        return self.model(x)


class MyClassifier():
    ''' 
    MyClassifier wrapper for the best model. 
    Do not change the class name. Do not change any of the existing function names.
    '''
    
    def __init__(self):
        # class labels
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
        
        # additional attributes
        self.device = torch.device("cpu")
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize(256),           
            transforms.CenterCrop(224),      
            transforms.ToTensor(),  
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        
    def setup(self, f_load=True):
        ''' 
        This function will initialise your model. 
        You will need to load the model architecture and load any saved weights file your model relies on.
        '''
        self.model = Classifier(f_load=f_load)
        self.model.to(self.device)
        self.model.eval()
            
    def test_image(self, image: Image.Image) -> str:
        ''' 
        This function will be given a PIL image, 
        and should return the predicted class label for that image. 
        '''
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(img_tensor)
            _, preds = torch.max(outputs, 1)
        return self.class_labels[preds.item()]
    
    def test_image_calibrated(self, image: Image.Image) -> bool:
        ''' 
        This function will be given a PIL image, 
        and should return True if the mushroom is poisonous and False otherwise.
        '''
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(img_tensor)
            _, preds = torch.max(outputs, 1)
        
        predicted_class = self.class_labels[preds.item()]
        # edible_1~5 → False, poisonous_1~5 → True
        is_poisonous = predicted_class.startswith("poisonous")
        return is_poisonous  
   
    



























        
