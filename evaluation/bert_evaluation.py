import json
import pandas as pd
from evaluate import load
from tqdm import tqdm
import sqlite3
from datetime import datetime

class BertEvaluator:
    def __init__(self, db_path: str = "rag_database.db"):
        self.db_path = db_path
        self.bertscore = load("bertscore")
        
    def load_test_cases(self, test_cases_path: str = "test_cases_with_refs.json") -> list:
        """Load test cases with reference answers"""
        try:
            with open(test_cases_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Test cases file {test_cases_path} not found.")
            return []
    
    def evaluate_answers(self, test_cases: list) -> pd.DataFrame:
        """Evaluate generated answers against references"""
        results = []
        
        for test_case in tqdm(test_cases, desc="Evaluating"):
            question = test_case['question']
            reference = test_case['reference_answer']
            
            # Simulate getting answer from system (you'd replace this with actual API call)
            generated = self._get_answer_from_system(question)
            
            if not generated:
                continue
            
            # Calculate BERTScore
            bert_results = self.bertscore.compute(
                predictions=[generated],
                references=[reference],
                lang="id",
                model_type="bert-base-multilingual-cased"
            )
            
            # Calculate length ratio
            gen_len = len(generated.split())
            ref_len = len(reference.split())
            length_ratio = gen_len / ref_len if ref_len > 0 else 0
            
            # Check for hallucinations (simple keyword check)
            ref_keywords = set(reference.lower().split())
            gen_keywords = set(generated.lower().split())
            hallucination_score = len(gen_keywords - ref_keywords) / len(gen_keywords) if gen_keywords else 0
            
            results.append({
                'question': question,
                'reference_length': ref_len,
                'generated_length': gen_len,
                'length_ratio': round(length_ratio, 2),
                'bertscore_precision': round(bert_results['precision'][0], 3),
                'bertscore_recall': round(bert_results['recall'][0], 3),
                'bertscore_f1': round(bert_results['f1'][0], 3),
                'hallucination_score': round(hallucination_score, 3),
                'generated_answer': generated[:200] + "..." if len(generated) > 200 else generated
            })
        
        return pd.DataFrame(results)
    
    def _get_answer_from_system(self, question: str) -> str:
        """Mock function - replace with actual system call"""
        # This is a placeholder - you should call your actual RAG system
        return f"Generated answer for: {question}"
    
    def generate_report(self, df: pd.DataFrame, output_path: str = "bertscore_report.json"):
        """Generate comprehensive evaluation report"""
        if df.empty:
            print("No results to report")
            return
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'summary': {
                'num_questions': len(df),
                'avg_bertscore_f1': df['bertscore_f1'].mean(),
                'avg_bertscore_precision': df['bertscore_precision'].mean(),
                'avg_bertscore_recall': df['bertscore_recall'].mean(),
                'avg_length_ratio': df['length_ratio'].mean(),
                'avg_hallucination': df['hallucination_score'].mean()
            },
            'detailed_results': df.to_dict('records')
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print("\n" + "="*60)
        print("BERTScore Evaluation Report")
        print("="*60)
        print(f"Questions evaluated: {report['summary']['num_questions']}")
        print(f"Average BERTScore F1: {report['summary']['avg_bertscore_f1']:.3f}")
        print(f"Average Precision: {report['summary']['avg_bertscore_precision']:.3f}")
        print(f"Average Recall: {report['summary']['avg_bertscore_recall']:.3f}")
        print(f"Average Length Ratio: {report['summary']['avg_length_ratio']:.2f}")
        print(f"Average Hallucination Score: {report['summary']['avg_hallucination']:.3f}")
        print("="*60)

if __name__ == "__main__":
    evaluator = BertEvaluator()
    
    # Load test cases with reference answers
    test_cases = evaluator.load_test_cases()
    
    if test_cases:
        print(f"Loaded {len(test_cases)} test cases")
        results_df = evaluator.evaluate_answers(test_cases)
        evaluator.generate_report(results_df)
    else:
        print("No test cases found. Please create test_cases_with_refs.json")