#!/bin/bash


# /home/nancy_dong/project/project/probe_uniform/dataset/redesign1014/661/DS600661_Test_hg38_sliding_Probes.fa
DIR="/home/nancy_dong/project/project/probe_target_pre/dataset/1030_541_661_bed_miss"
REFDIR="/home/data/nancy_dong/reference_new"
DB_HG19="$REFDIR/ucsc.hg19.fasta"
DB_HG38="$REFDIR/ucsc_hg38.fa"
OUTDIR="$DIR/blast_out"
mkdir -p "$OUTDIR"

for f in "$DIR"/*.fa; 
do
  [[ -e "$f" ]] || continue
  bn="$(basename "$f")"

  # 推荐仅按文件名判断，兼容 hg19 / gh19 的写法；需要按内容判断就匹配标题行以免误击序列
  if echo "$bn" | grep -qiE '(hg|gh)19' || grep -qiE '^>.*(hg|gh)19' "$f" >/dev/null; then
    DB="$DB_HG19"; tag="hg19"
  elif echo "$bn" | grep -qiE '(hg|gh)38' || grep -qiE '^>.*(hg|gh)38' "$f" >/dev/null; then
    DB="$DB_HG38"; tag="hg38"
  else
    echo "跳过：$f（未检测到 hg19/hg38 关键字）" >&2
    continue
  fi

  txt="$OUTDIR/${bn%.fa}_vs_${tag}.txt"

  # 先写表头（TSV）
  printf "qaccver\tsaccver\tevalue\tpident\tlength\tqstart\tqend\tsstart\tsend\tqseq\tsseq\n" > "$txt"

  # 追加 BLAST 结果
  blastn -query "$f" \
    -db "$DB" \
    -evalue 1e-20 -word_size 10 \
    -outfmt "6 qaccver saccver evalue pident length qstart qend sstart send qseq sseq" \
    -dust no -perc_identity 90 -dbsize 3000000000 -num_threads 8 >> "$txt"


done
