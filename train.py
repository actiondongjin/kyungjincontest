import pandas as pd
import json
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
import numpy as np

SEED = 2022105477
np.random.seed(SEED)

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
            
            history_text = ""
            for h in history[-3:]: 
                role = h.get('role', 'unknown')
                if role == 'assistant_action':
                    history_text += f"\nAction: {h.get('name', '')} - {h.get('result_summary', '')}"
                else:
                    history_text += f"\n{role}: {str(h.get('content', ''))[:100]}"
            text_input = f"{history_text} [TASK] {prompt}"
            
            data.append({
                'id': row.get('id'),
                'history_len': history_len,
                'git_dirty': git_dirty,
                'last_action_ci': last_action_ci,
                'action_transition': action_transition,
                'text_input': text_input
            })
    return pd.DataFrame(data)

print("데이터 준비 중...")
train_df = extract_hybrid_features('data/train.jsonl')
labels_df = pd.read_csv('data/train_labels.csv')
train_df = train_df.merge(labels_df, on='id')

le = LabelEncoder()
train_df['label'] = le.fit_transform(train_df['action'])

# 라벨 인코더 저장 (제출 필수 파일 1)
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("파이프라인 구축 및 학습 시작...")
preprocessor = ColumnTransformer(
    transformers=[
        ('text', TfidfVectorizer(ngram_range=(1, 2), max_features=30000), 'text_input'),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['last_action_ci', 'action_transition']),
        ('num', StandardScaler(), ['history_len', 'git_dirty'])
    ]
)

clf1 = LogisticRegression(max_iter=1500, random_state=SEED, C=1.5, class_weight='balanced')
clf2 = SGDClassifier(loss='log_loss', max_iter=1500, random_state=SEED, alpha=1e-4, class_weight='balanced')

ensemble_model = VotingClassifier(estimators=[('lr', clf1), ('sgd', clf2)], voting='soft')

final_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', ensemble_model)])
final_pipeline.fit(train_df, train_df['label'])

# 완성된 하이브리드 파이프라인 저장 (제출 필수 파일 2)
with open('ml_model.pkl', 'wb') as f:
    pickle.dump(final_pipeline, f)

print("✅ 학습 완료! ml_model.pkl 과 label_encoder.pkl 이 생성되었습니다.")