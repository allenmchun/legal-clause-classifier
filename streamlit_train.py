import pandas as pd
from setfit import SetFitModel, SetFitTrainer
from datasets import Dataset
from sentence_transformers.losses import CosineSimilarityLoss
import os

# setup paths
base_dir = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(base_dir, "my_legal_model")

print(f"Model will be saved to: {output_path}")

# basic training data
data = [
    # indemnity
    {"text": "Contractor shall indemnify and hold Client harmless from any claims.", "label": "Indemnity"},
    {"text": "Supplier agrees to defend and indemnify Buyer against all damages.", "label": "Indemnity"},
    {"text": "The Provider accepts liability for third-party claims and will reimburse the Client.", "label": "Indemnity"},
    {"text": "User agrees to indemnify the Company from any lawsuits arising from use.", "label": "Indemnity"},
    {"text": "You agree to hold us harmless from any demands or legal fees.", "label": "Indemnity"},
    
    # termination
    {"text": "Either party may terminate this agreement with 30 days written notice.", "label": "Termination"},
    {"text": "This contract shall automatically terminate upon completion of the services.", "label": "Termination"},
    {"text": "The Client reserves the right to cancel this agreement immediately for cause.", "label": "Termination"},
    {"text": "Upon expiration, all rights granted herein shall cease.", "label": "Termination"},
    {"text": "This agreement may be dissolved by mutual consent.", "label": "Termination"},
    
    # confidentiality
    {"text": "Recipient shall not disclose Proprietary Information to any third party.", "label": "Confidentiality"},
    {"text": "All data exchanged shall be treated as strictly confidential.", "label": "Confidentiality"},
    {"text": "The parties agree to keep all trade secrets private and secure.", "label": "Confidentiality"},
    {"text": "This non-disclosure obligation survives the termination of the agreement.", "label": "Confidentiality"},
    {"text": "You may not share our internal documents with competitors.", "label": "Confidentiality"},
    
    # liability 
    {"text": "In no event shall the Company be liable for indirect or consequential damages.", "label": "Liability"},
    {"text": "Our total liability shall not exceed the fees paid in the last 12 months.", "label": "Liability"},
    {"text": "Seller's aggregate liability is capped at $50,000.", "label": "Liability"},
    {"text": "We are not responsible for lost profits or data loss.", "label": "Liability"},
    {"text": "The maximum penalty under this clause is limited to the contract price.", "label": "Liability"},
    
    # force majeure 
    {"text": "Neither party shall be liable for failure to perform due to acts of God.", "label": "Force Majeure"},
    {"text": "Performance is excused in the event of war, strikes, or epidemics.", "label": "Force Majeure"},
    {"text": "No liability attaches for delays caused by circumstances beyond reasonable control.", "label": "Force Majeure"},
    {"text": "In the event of a natural disaster, obligations are suspended.", "label": "Force Majeure"},
    {"text": "Fires, floods, and government actions shall be considered excusable delays.", "label": "Force Majeure"},
]

df = pd.DataFrame(data)
dataset = Dataset.from_pandas(df)

# train model
model = SetFitModel.from_pretrained("sentence-transformers/paraphrase-mpnet-base-v2")

trainer = SetFitTrainer(
    model=model,
    train_dataset=dataset,
    loss_class=CosineSimilarityLoss, # <--- UPDATED: Using the class, not a string
    metric="accuracy",
    batch_size=16,
    num_iterations=20, 
    num_epochs=1,
)

trainer.train()

# save
model.save_pretrained(output_path)
print(f"Success, model saved to {output_path}")