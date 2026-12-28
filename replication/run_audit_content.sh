#!/bin/bash
cd /home/zixiongsu/steering
rm -f results/AUDIT_CONTENT_DONE
declare -A CACHE=( [r1aqa]=mmau_r1aqa [omni7b]=mmau_qwen25omni [omni3b]=mmau_omni3b [voxtral]=mmau_voxtral )
for tag in r1aqa omni7b omni3b voxtral; do
  until grep -q "== $tag exit" cache/run_tokens.log; do sleep 20; done
  .venv/bin/python audit_content.py --tok cache/tok_$tag.pt --cache cache/${CACHE[$tag]}.pt --out results/audit_content_$tag.json > results/audit_content_$tag.log 2>&1
  echo "$tag exit $?" >> results/audit_content_run.log
done
echo done > results/AUDIT_CONTENT_DONE
