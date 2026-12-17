"""Real MLflow training; validation selects parameters, test is evaluated once."""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score, RocCurveDisplay
from sklearn.pipeline import Pipeline
from sklearn.utils import estimator_html_repr


def pipeline(c=1.0, ngram=1):
    features=ColumnTransformer([('tfidf',TfidfVectorizer(max_features=30000,min_df=2,ngram_range=(1,ngram),sublinear_tf=True),'text')])
    return Pipeline([('features',features),('classifier',LogisticRegression(C=c,class_weight='balanced',max_iter=1000,random_state=42))])


def metrics(y,pred,prob):
    return {'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'macro_f1':float(f1_score(y,pred,average='macro')),'roc_auc':float(roc_auc_score(y,prob))}


def main(tuning=False):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default='dataset_preprocessing')
    parser.add_argument('--output',default='training_output')
    parser.add_argument('--experiment',default='SML-Muhammad-Habib-Rafi')
    args=parser.parse_args()
    assert platform.python_version()=='3.12.7',platform.python_version()
    assert mlflow.__version__=='2.19.0'
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI','http://127.0.0.1:5000'))
    mlflow.set_experiment(args.experiment)
    data=Path(args.data); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    train,val,test=[pd.read_csv(data/f'{name}.csv',keep_default_na=False) for name in ['train','validation','test']]
    for frame in [train,val,test]:
        assert frame.label.isin([0,1]).all() and frame.text.str.strip().ne('').all()
    mlflow.sklearn.autolog(disable=tuning,log_models=True,log_input_examples=True,log_model_signatures=True)
    with mlflow.start_run(run_name='manual-hyperparameter-tuning' if tuning else 'baseline-autolog') as run:
        mlflow.set_tags({'author':'Muhammad Habib Rafi','dataset':'Steam Cities Skylines II','label_source':'original recommendation','logging_mode':'manual' if tuning else 'autolog'})
        candidates=[]; best=None; best_score=-1
        started=time.perf_counter()
        for c,ngram in ([(.3,1),(1.,1),(3.,1),(.3,2),(1.,2),(3.,2)] if tuning else [(1.,1)]):
            model=pipeline(c,ngram)
            if tuning:
                with mlflow.start_run(run_name=f'C={c}-ngram={ngram}',nested=True):
                    mlflow.log_params({'C':c,'ngram_max':ngram,'max_features':30000,'seed':42})
                    model.fit(train[['text']],train.label)
                    score=f1_score(val.label,model.predict(val[['text']]),average='macro')
                    mlflow.log_metric('validation_macro_f1',score)
            else:
                model.fit(train[['text']],train.label)
                score=f1_score(val.label,model.predict(val[['text']]),average='macro')
            candidates.append({'C':c,'ngram_max':ngram,'validation_macro_f1':score})
            if score>best_score:
                best,best_score=model,score
        pred=best.predict(test[['text']]); prob=best.predict_proba(test[['text']])[:,1]
        result=metrics(test.label,pred,prob)
        train_pred=best.predict(train[['text']])
        train_metrics=metrics(train.label,train_pred,best.predict_proba(train[['text']])[:,1])
        result.update({'training_'+key:value for key,value in train_metrics.items()})
        result.update(validation_macro_f1=float(best_score),training_seconds=time.perf_counter()-started,train_rows=len(train),validation_rows=len(val),test_rows=len(test))
        mlflow.log_metrics(result)
        if tuning:
            (out/'estimator.html').write_text(estimator_html_repr(best),encoding='utf-8')
            (out/'metric_info.json').write_text(json.dumps({'test':{'split':'test.csv','metrics':metrics(test.label,pred,prob)},'training':{'split':'train.csv','metrics':train_metrics}},indent=2),encoding='utf-8')
            ConfusionMatrixDisplay.from_predictions(train.label,train_pred)
            plt.tight_layout(); plt.savefig(out/'training_confusion_matrix.png'); plt.close()
            for artifact in ['estimator.html','metric_info.json','training_confusion_matrix.png']:
                mlflow.log_artifact(str(out/artifact))
        if tuning:
            mlflow.log_params({'C':best.named_steps['classifier'].C,'ngram_max':best.named_steps['features'].named_transformers_['tfidf'].ngram_range[1],'max_features':30000,'seed':42,'selection':'validation_macro_f1'})
            mlflow.sklearn.log_model(best,'model',signature=infer_signature(train[['text']].head(5),best.predict(train[['text']].head(5))),input_example=train[['text']].head(3),pip_requirements=['mlflow==2.19.0','scikit-learn==1.5.2','pandas==2.2.3','numpy==1.26.4','cloudpickle==3.1.0'])
        ConfusionMatrixDisplay.from_predictions(test.label,pred,display_labels=['Tidak rekomendasi','Rekomendasi'])
        plt.tight_layout(); plt.savefig(out/'confusion_matrix.png'); plt.close()
        RocCurveDisplay.from_predictions(test.label,prob)
        plt.tight_layout(); plt.savefig(out/'roc_curve.png'); plt.close()
        pd.DataFrame(candidates).to_csv(out/'tuning_results.csv',index=False)
        pd.DataFrame({'actual':test.label,'prediction':pred,'probability_positive':prob}).to_csv(out/'test_predictions.csv',index=False)
        (out/'classification_report.json').write_text(json.dumps(classification_report(test.label,pred,output_dict=True,zero_division=0),indent=2),encoding='utf-8')
        provenance={'python':platform.python_version(),'mlflow':mlflow.__version__,'data_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in data.glob('*.csv')}}
        (out/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
        mlflow.log_artifacts(str(out),artifact_path='evaluation')
        # Export the exact logged model for CI, Docker and local serving.
        model_path=out/'model'
        mlflow.artifacts.download_artifacts(run_id=run.info.run_id,artifact_path='model',dst_path=str(out))
        result.update(run_id=run.info.run_id,model_uri=f'runs:/{run.info.run_id}/model',tracking_uri=mlflow.get_tracking_uri())
        (out/'run_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
