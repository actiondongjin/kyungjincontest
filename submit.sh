#!/bin/bash

#SBATCH --job-name=Competition
#SBATCH --partition=batch_ugrad
#SBATCH --nodelist=aurora-g7
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH --time=1-00:00:00
#SBATCH -o logs/slurm-%j.out
#SBATCH -e logs/slurm-%j.err


source /data/jimmy02dj/miniconda3/bin/activate
conda activate env

# 잘 활성화 됐는지 확인용 출력 (로그 파일에 찍힘)
echo "Activated Python: $(which python)"
echo "Node: $(hostname)"

# ------------------------------------------------------
# 2. 파이썬 코드 실행
# ------------------------------------------------------
python /data/jimmy02dj/repos/경진대회/1차시도/student.py

exit 0