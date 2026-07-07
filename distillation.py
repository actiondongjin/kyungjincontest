import pandas as pd
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
import numpy as np
import pickle

SEED = 2022105477
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. 완벽한 EDA 기반 피처 추출 (v7과 동일)
# ==========================================
def extract_hybrid_features(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            row = json.loads(line)
            
            meta = row.get('session_meta', {})
            ws = meta.get('workspace', {})
            history = row.get('history', [])
            prompt = row.get('current_prompt', '')
            
            # 수치형 & 범주형 피처
            history_len = len(history)
            git_dirty = 1 if ws.get('git_dirty', False) else 0
            ci_status = ws.get('last_ci_status', 'none')
            
            actions = [h.get('name', 'none') for h in history if h.get('role') == 'assistant_action']
            last_action = actions[-1] if len(actions) > 0 else 'none'
            prev_action = actions[-2] if len(actions) > 1 else 'none'
            
            last_action_ci = f"{last_action}_{ci_status}"
            action_transition = f"{prev_action}_{last_action}"
            
            # 텍스트 피처 (LLM용 원본 텍스트와 ML용 정제 텍스트 모두 저장)
            llm_text = f"[Context]\nTier: N/A, Tokens: 0\n[History]" # LLM Teacher 입력용
            ml_text = "" # Student 입력용
            
            for h in history[-3:]:
                role = h.get('role', 'unknown')
                if role == 'assistant_action':
                    llm_text += f"\nAction: {h.get('name', '')} - {h.get('result_summary', '')}"
                    ml_text += f"\nAction: {h.get('name', '')} - {h.get('result_summary', '')}"
                else:
                    llm_text += f"\n{role}: {str(h.get('content', ''))[:150]}"
                    ml_text += f"\n{role}: {str(h.get('content', ''))[:100]}"
            
            llm_text += f"\n[Current Prompt]\n{prompt}\n[Next Action]: "
            ml_text += f" [TASK] {prompt}"
            
            data.append({
                'id': row.get('id'),
                'history_len': history_len,
                'git_dirty': git_dirty,
                'last_action_ci': last_action_ci,
                'action_transition': action_transition,
                'ml_text': ml_text,
                'llm_text': llm_text
            })
    return pd.DataFrame(data)

print("데이터 로드 중...")
train_df = extract_hybrid_features('data/train.jsonl')
labels_df = pd.read_csv('data/train_labels.csv')
train_df = train_df.merge(labels_df, on='id')

le = LabelEncoder()
y_hard = le.fit_transform(train_df['action'])
num_classes = len(le.classes_)

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

# ==========================================
# 2. Student 입력용 정형 데이터 전처리 (ColumnTransformer)
# ==========================================
print("Student 모델용 피처 전처리 중...")
preprocessor = ColumnTransformer(
    transformers=[
        ('text', TfidfVectorizer(ngram_range=(1, 2), max_features=10000), 'ml_text'),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['last_action_ci', 'action_transition']),
        ('num', StandardScaler(), ['history_len', 'git_dirty'])
    ]
)
X_student_sparse = preprocessor.fit_transform(train_df)
X_student = torch.tensor(X_student_sparse.toarray(), dtype=torch.float32)

with open('preprocessor.pkl', 'wb') as f:
    pickle.dump(preprocessor, f)

# ==========================================
# 3. Teacher (Qwen 0.5B) 로부터 Soft Labels 추출
# ==========================================
print("Teacher 모델(Qwen) 불러오기 및 Soft Labels 추출 중... (시간이 조금 걸립니다)")
# 주의: 이전에 최고점을 찍었던 submit_model (v5) 경로를 지정하세요!
teacher_model_path = "./submit_model_v5" 
tokenizer = AutoTokenizer.from_pretrained(teacher_model_path)
teacher_model = AutoModelForSequenceClassification.from_pretrained(teacher_model_path).to(device)
teacher_model.eval()

teacher_logits_list = []
batch_size = 8

with torch.inference_mode():
    for i in range(0, len(train_df), batch_size):
        batch_texts = train_df['llm_text'].iloc[i:i+batch_size].tolist()
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        outputs = teacher_model(**inputs)
        teacher_logits_list.append(outputs.logits.cpu())

teacher_logits = torch.cat(teacher_logits_list, dim=0)

# ==========================================
# 4. Student (초경량 DNN) 아키텍처 정의
# ==========================================
class StudentDNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(StudentDNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        return self.net(x)

student_model = StudentDNN(input_dim=X_student.shape[1], num_classes=num_classes).to(device)
optimizer = torch.optim.AdamW(student_model.parameters(), lr=1e-3)

# ==========================================
# 5. 지식 증류 (Knowledge Distillation) 학습 루프
# ==========================================
def distillation_loss(student_logits, teacher_logits, labels, T=3.0, alpha=0.5):
    # 1. 진짜 정답(Hard Label)과의 오차 (CrossEntropy)
    hard_loss = F.cross_entropy(student_logits, labels)
    # 2. Teacher의 고민 흔적(Soft Label)과의 오차 (KL-Divergence)
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
        reduction='batchmean'
    ) * (T * T)
    return alpha * hard_loss + (1 - alpha) * soft_loss

dataset = TensorDataset(X_student, teacher_logits, torch.tensor(y_hard))
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

print("Student 모델 지식 증류 학습 시작...")
epochs = 10
student_model.train()

for epoch in range(epochs):
    total_loss = 0
    for x_batch, t_logits_batch, y_batch in dataloader:
        x_batch, t_logits_batch, y_batch = x_batch.to(device), t_logits_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        s_logits_batch = student_model(x_batch)
        
        # Temperature(T)와 비율(alpha)을 조정하여 Teacher의 지식을 흡수
        loss = distillation_loss(s_logits_batch, t_logits_batch, y_batch, T=3.0, alpha=0.3)
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")

# 완성된 초경량 Student 모델 저장
torch.save(student_model.state_dict(), "student_model.pth")
print("🎉 증류 완료! 5MB짜리 student_model.pth 가 생성되었습니다.")