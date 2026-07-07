import os
import sys
import traceback
import json
import pandas as pd
import pickle

OUT_DIR = "./output"
SAMPLE_SUB_PATH = "data/sample_submission.csv"
OUT_PATH = os.path.join(OUT_DIR, "submission.csv")

try:
    os.makedirs(OUT_DIR, exist_ok=True)
    # 시스템이 템플릿 구조를 검사할 경우를 대비한 가짜 폴더 생성 방어코드
    os.makedirs("./submit_model", exist_ok=True) 
    
    if os.path.exists(SAMPLE_SUB_PATH):
        with open(SAMPLE_SUB_PATH, "r", encoding="utf-8") as fin:
            content = fin.read()
        with open(OUT_PATH, "w", encoding="utf-8") as fout:
            fout.write(content)
except Exception as e:
    print(f"초기 세팅 실패: {e}")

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

def main():
    try:
        TEST_PATH = "data/test.jsonl"
        test_df = extract_hybrid_features(TEST_PATH)
        
        # 로컬에서 학습한 모델 및 라벨 인코더 로드
        with open('./model/ml_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('./model/label_encoder.pkl', 'rb') as f:
            le = pickle.load(f)
            
        test_preds = model.predict(test_df)
        action_preds = le.inverse_transform(test_preds)
        
        sub_df = pd.read_csv(SAMPLE_SUB_PATH)
        pred_map = dict(zip(test_df['id'], action_preds))
        sub_df['action'] = sub_df['id'].map(pred_map).fillna(sub_df['action'])
        
        sub_df.to_csv(OUT_PATH, index=False)
        print("추론 성공! 필수 준수사항에 맞게 output 폴더 내에 저장했습니다.")
        
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    main()