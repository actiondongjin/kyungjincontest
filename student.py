import pandas as pd
import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.preprocessing import LabelEncoder
import numpy as np

SEED = 2022105477
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("🚀 1단계: 데이터 로드 및 선생님과 동일한 '자연어 문맥' 생성")
def create_prompt(row):
    meta = row.get('session_meta', {})
    ws = meta.get('workspace', {})
    history = row.get('history', [])
    prompt = row.get('current_prompt', '')
    
    git_dirty = 1 if ws.get('git_dirty', False) else 0
    ci_status = ws.get('last_ci_status', 'none')
    
    # 7B Teacher가 읽었던 것과 100% 동일한 텍스트를 구성합니다.
    text = f"[Context] Git={git_dirty}, CI={ci_status}\n[History]"
    for h in history[-4:]:
        role = h.get('role', 'unknown')
        if role == 'assistant_action':
            text += f"\nAction: {h.get('name', '')} - {h.get('result_summary', '')}"
        else:
            text += f"\n{role}: {str(h.get('content', ''))[:200]}"
            
    text += f"\n[Task] {prompt}\n[Next Action]: "
    return text

train_df = pd.DataFrame([json.loads(line) for line in open('data/train.jsonl', 'r', encoding='utf-8') if line.strip()])
labels_df = pd.read_csv('data/train_labels.csv')
train_df = train_df.merge(labels_df, on='id')
train_df['text'] = train_df.apply(create_prompt, axis=1)

le = LabelEncoder()
y_hard = le.fit_transform(train_df['action'])
num_classes = len(le.classes_)

print("🚀 2단계: 1타 강사(7B)의 비법 노트 로드")
# 이전에 7B 모델을 돌려 뽑아둔 확률 분포(Soft Labels)를 불러옵니다.
try:
    teacher_logits = torch.load("teacher_logits.pt").to(device)
except FileNotFoundError:
    print("🚨 에러: teacher_logits.pt 파일이 없습니다! 7B Teacher 스크립트를 먼저 실행해주세요.")
    exit()

print("🚀 3단계: 똑똑한 Student (Qwen-0.5B) 로드 및 LoRA 세팅")
model_name = "Qwen/Qwen2.5-Coder-0.5B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

student_model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=num_classes, problem_type="single_label_classification"
)
student_model.config.pad_token_id = tokenizer.pad_token_id

peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS, inference_mode=False, r=8, lora_alpha=16, lora_dropout=0.1,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]
)
student_model = get_peft_model(student_model, peft_config).to(device)

print("🚀 4단계: LLM-to-LLM 지식 증류 학습 시작!")
# 텍스트 토큰화
encodings = tokenizer(train_df['text'].tolist(), truncation=True, padding=True, max_length=512, return_tensors="pt")
dataset = TensorDataset(encodings['input_ids'], encodings['attention_mask'], teacher_logits, torch.tensor(y_hard))
dataloader = DataLoader(dataset, batch_size=4, shuffle=True) # 0.5B 모델이므로 배치 사이즈 4

optimizer = torch.optim.AdamW(student_model.parameters(), lr=2e-4)
student_model.train()

epochs = 4
for epoch in range(epochs):
    total_loss = 0
    for input_ids, attention_mask, t_logits_batch, y_batch in dataloader:
        input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
        t_logits_batch, y_batch = t_logits_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        
        # Student(0.5B)의 예측값
        outputs = student_model(input_ids=input_ids, attention_mask=attention_mask)
        s_logits_batch = outputs.logits
        
        # Loss 계산: 진짜 정답(30%) + 선생님의 고민 흔적(70%)
        T = 4.0
        hard_loss = F.cross_entropy(s_logits_batch, y_batch)
        soft_loss = F.kl_div(
            F.log_softmax(s_logits_batch / T, dim=1),
            F.softmax(t_logits_batch / T, dim=1),
            reduction='batchmean'
        ) * (T * T)
        
        loss = 0.3 * hard_loss + 0.7 * soft_loss
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")

print("🚀 5단계: 제출용 순정 모델 병합 및 저장")
merged_model = student_model.merge_and_unload().to(torch.float16)
merged_model.save_pretrained("./submit_model")
tokenizer.save_pretrained("./submit_model")
print("🎉 LLM-to-LLM 지식 증류 완료! 1GB짜리 강력한 submit_model이 생성되었습니다.")