import pandas as pd
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
import numpy as np
import pickle

SEED = 2022105477
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("🚀 1단계: 완벽한 데이터 로드 및 EDA 피처 추출 (v7 구조)")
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
            
            history_len = len(history)
            git_dirty = 1 if ws.get('git_dirty', False) else 0
            ci_status = ws.get('last_ci_status', 'none')
            
            actions = [h.get('name', 'none') for h in history if h.get('role') == 'assistant_action']
            last_action = actions[-1] if len(actions) > 0 else 'none'
            prev_action = actions[-2] if len(actions) > 1 else 'none'
            last_action_ci = f"{last_action}_{ci_status}"
            action_transition = f"{prev_action}_{last_action}"
            
            # 거대 Teacher(7B)가 읽을 풍부한 텍스트
            llm_text = f"[Context] Git={git_dirty}, CI={ci_status}\n[History]"
            ml_text = ""
            for h in history[-4:]:
                role = h.get('role', 'unknown')
                if role == 'assistant_action':
                    llm_text += f"\nAction: {h.get('name', '')} - {h.get('result_summary', '')}"
                    ml_text += f"\nAction: {h.get('name', '')} - {h.get('result_summary', '')}"
                else:
                    llm_text += f"\n{role}: {str(h.get('content', ''))[:200]}"
                    ml_text += f"\n{role}: {str(h.get('content', ''))[:100]}"
            llm_text += f"\n[Task] {prompt}\n[Next Action]: "
            ml_text += f" [TASK] {prompt}"
            
            data.append({
                'id': row.get('id'), 'history_len': history_len, 'git_dirty': git_dirty,
                'last_action_ci': last_action_ci, 'action_transition': action_transition,
                'ml_text': ml_text, 'llm_text': llm_text
            })
    return pd.DataFrame(data)

train_df = extract_hybrid_features('data/train.jsonl')
labels_df = pd.read_csv('data/train_labels.csv')
train_df = train_df.merge(labels_df, on='id')

le = LabelEncoder()
y_hard = le.fit_transform(train_df['action'])
num_classes = len(le.classes_)
with open('label_encoder.pkl', 'wb') as f: pickle.dump(le, f)

print("🚀 2단계: 24GB VRAM을 꽉 채우는 Qwen-7B 1타 강사(Teacher) 초빙 및 학습")
# 7B 모델을 RTX 3090에 올리기 위한 bfloat16 필수 적용
model_name = "Qwen/Qwen2.5-Coder-7B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# 3090 메모리 최적화를 위해 bfloat16으로 로드 (약 14GB 차지)
teacher_model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=num_classes, problem_type="single_label_classification", torch_dtype=torch.bfloat16
)
teacher_model.config.pad_token_id = tokenizer.pad_token_id

peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS, inference_mode=False, r=8, lora_alpha=16, lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"]
)
teacher_model = get_peft_model(teacher_model, peft_config)

class TeacherDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(texts.tolist(), truncation=True, padding=True, max_length=512)
        self.labels = labels
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    def __len__(self): return len(self.labels)

teacher_dataset = TeacherDataset(train_df['llm_text'], y_hard)

# 24GB 메모리가 터지지 않도록 Batch 2, Accumulation 4로 조절 (실질 배치 사이즈 8)
training_args = TrainingArguments(
    output_dir='./teacher_results', num_train_epochs=3, 
    per_device_train_batch_size=2, gradient_accumulation_steps=4,
    learning_rate=2e-4, fp16=False, bf16=True, logging_steps=50, report_to="none"
)
trainer = Trainer(model=teacher_model, args=training_args, train_dataset=teacher_dataset)
trainer.train()

print("🚀 3단계: 1타 강사의 비법 노트(Soft Labels) 추출")
teacher_model.eval()
teacher_logits_list = []
with torch.inference_mode():
    for i in range(0, len(train_df), 4): # 메모리 관리를 위해 배치 4로 추론
        inputs = tokenizer(train_df['llm_text'].iloc[i:i+4].tolist(), return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        outputs = teacher_model(**inputs)
        teacher_logits_list.append(outputs.logits.cpu().float())
teacher_logits = torch.cat(teacher_logits_list, dim=0)
# 안전하게 비법 노트 저장
torch.save(teacher_logits, "teacher_logits.pt")
del teacher_model # VRAM 공간 확보를 위해 무거운 7B 메모리에서 해제
torch.cuda.empty_cache()

print("🚀 4단계: Student(5MB) 피처 전처리")
preprocessor = ColumnTransformer(
    transformers=[
        ('text', TfidfVectorizer(ngram_range=(1, 2), max_features=10000), 'ml_text'),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['last_action_ci', 'action_transition']),
        ('num', StandardScaler(), ['history_len', 'git_dirty'])
    ]
)
X_student = torch.tensor(preprocessor.fit_transform(train_df).toarray(), dtype=torch.float32)
with open('preprocessor.pkl', 'wb') as f: pickle.dump(preprocessor, f)

print("🚀 5단계: 지식 증류 (KL-Divergence)를 통한 Student 폭풍 성장")
class StudentDNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(StudentDNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    def forward(self, x): return self.net(x)

student_model = StudentDNN(input_dim=X_student.shape[1], num_classes=num_classes).to(device)
optimizer = torch.optim.AdamW(student_model.parameters(), lr=1e-3)

dataset = TensorDataset(X_student, teacher_logits, torch.tensor(y_hard))
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

student_model.train()
for epoch in range(15):
    total_loss = 0
    for x_batch, t_logits_batch, y_batch in dataloader:
        x_batch, t_logits_batch, y_batch = x_batch.to(device), t_logits_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        s_logits_batch = student_model(x_batch)
        
        # Soft Loss(비법 노트) 70%, Hard Loss(원래 정답) 30% 비율로 흡수
        T = 4.0
        hard_loss = F.cross_entropy(s_logits_batch, y_batch)
        soft_loss = F.kl_div(F.log_softmax(s_logits_batch / T, dim=1), F.softmax(t_logits_batch / T, dim=1), reduction='batchmean') * (T * T)
        loss = 0.3 * hard_loss + 0.7 * soft_loss
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Student Epoch {epoch+1}/15, Loss: {total_loss/len(dataloader):.4f}")

torch.save(student_model.state_dict(), "student_model.pth")
print("🎉 완벽한 5MB짜리 Student 모델이 완성되었습니다! (student_model.pth)")