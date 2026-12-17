"""python -m analysis2.multiclass_analysis [--results ... --trees ... --rebuild]"""
from analysis2.common import pipeline
from analysis2.multiclass_analysis import data

if __name__ == "__main__":
    pipeline.main(data, "multiclass")
