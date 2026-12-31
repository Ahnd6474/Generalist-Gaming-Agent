from scripts.prepare_repaired_model_tool import prepare,ROOT

OUT=ROOT/'.tools/efficient-model-sft-v1'
DATASET='flowkite/gga-efficient-model-records-v1'
KERNEL='flowkite/gga-efficient-model-sft'


if __name__=='__main__':
    prepare(out=OUT,saved=OUT/'preserved',base=ROOT/'.tools/model-tool-replay-v1',dataset=DATASET,
            kernel=KERNEL,session=388264988,source_dir='source-run',efficient=True)
