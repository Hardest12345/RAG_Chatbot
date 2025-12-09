"""
Evaluation Script for RAG Chatbot
Mengukur: EM/F1, BERTScore, Hallucination Rate, Attribution P/R, Latency
"""

import json
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import requests
from sklearn.metrics import f1_score
from bert_score import score as bert_score
import time
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

# ==================== TEST DATASET ====================

TEST_QUESTIONS = [
    {
        "question": "Cara membuat KTP baru?",
        "expected_doc_ids": ["diskominfo_001"],
        "expected_answer_contains": ["F.1.01", "pengantar RT", "biodata"],
        "question_type": "procedure"
    },
    {
        "question": "Apa saja syarat membuat KTP?",
        "expected_doc_ids": ["diskominfo_001"],
        "expected_answer_contains": ["pengantar", "fotokopi", "pendidikan"],
        "question_type": "requirement"
    },
    {
        "question": "Dokumen apa yang diperlukan untuk pencatatan biodata WNI?",
        "expected_doc_ids": ["diskominfo_001"],
        "expected_answer_contains": ["pengantar", "RT", "RW", "fotokopi"],
        "question_type": "requirement"
    },
    {
        "question": "Bagaimana prosedur pencatatan biodata?",
        "expected_doc_ids": ["diskominfo_001"],
        "expected_answer_contains": ["mengisi", "menyerahkan", "Dinas"],
        "question_type": "procedure"
    },
    # Tambahkan lebih banyak test cases
]

# ==================== EVALUATION METRICS ====================

class RAGEvaluator:
    def __init__(self, api_url: str = "http://localhost:5001"):
        self.api_url = api_url
        self.results = []
    
    def exact_match(self, predicted: str, expected: List[str]) -> float:
        """
        Exact Match (EM): Apakah semua expected keywords ada dalam predicted
        """
        predicted_lower = predicted.lower()
        matches = sum(1 for keyword in expected if keyword.lower() in predicted_lower)
        return matches / len(expected) if expected else 0.0
    
    def token_f1(self, predicted: str, expected: List[str]) -> float:
        """
        Token-level F1 Score
        """
        pred_tokens = set(predicted.lower().split())
        expected_tokens = set(' '.join(expected).lower().split())
        
        if not expected_tokens:
            return 0.0
        
        true_positive = len(pred_tokens & expected_tokens)
        precision = true_positive / len(pred_tokens) if pred_tokens else 0.0
        recall = true_positive / len(expected_tokens) if expected_tokens else 0.0
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1
    
    def attribution_metrics(self, citations: List[Dict], expected_doc_ids: List[str]) -> Tuple[float, float]:
        """
        Attribution Precision & Recall:
        - Precision: berapa banyak citations yang benar dari total citations
        - Recall: berapa banyak expected docs yang di-cite
        """
        if not citations:
            return 0.0, 0.0
        
        cited_doc_ids = set([c['doc_id'] for c in citations])
        expected_set = set(expected_doc_ids)
        
        true_positive = len(cited_doc_ids & expected_set)
        
        precision = true_positive / len(cited_doc_ids) if cited_doc_ids else 0.0
        recall = true_positive / len(expected_set) if expected_set else 0.0
        
        return precision, recall
    
    def calculate_bert_score(self, predicted: str, reference: str) -> float:
        """
        BERTScore untuk semantic similarity
        """
        try:
            P, R, F1 = bert_score([predicted], [reference], lang='id', verbose=False)
            return F1.item()
        except Exception as e:
            print(f"Error calculating BERTScore: {e}")
            return 0.0
    
    def evaluate_single_query(self, test_case: Dict) -> Dict:
        """
        Evaluate single query
        """
        question = test_case['question']
        expected_doc_ids = test_case['expected_doc_ids']
        expected_keywords = test_case['expected_answer_contains']
        
        # Send request
        start_time = time.time()
        try:
            response = requests.post(
                f"{self.api_url}/ask",
                data={"question": question},
                timeout=30
            )
            latency = (time.time() - start_time) * 1000
            
            if response.status_code != 200:
                return {
                    "question": question,
                    "error": f"HTTP {response.status_code}",
                    "latency_ms": latency
                }
            
            data = response.json()
            
            # Calculate metrics
            em_score = self.exact_match(data['answer'], expected_keywords)
            f1_score_val = self.token_f1(data['answer'], expected_keywords)
            
            attr_precision, attr_recall = self.attribution_metrics(
                data.get('citations', []),
                expected_doc_ids
            )
            
            # Reference answer (gabungan expected keywords)
            reference = ' '.join(expected_keywords)
            bert_f1 = self.calculate_bert_score(data['answer'], reference)
            
            # Hallucination detection
            hallucination_risk = data.get('hallucination_risk', 0.0)
            
            result = {
                "question": question,
                "question_type": test_case['question_type'],
                "answer": data['answer'],
                "answer_type": data['answer_type'],
                "confidence": data['confidence'],
                "hallucination_risk": hallucination_risk,
                "em_score": round(em_score, 3),
                "f1_score": round(f1_score_val, 3),
                "bert_f1": round(bert_f1, 3),
                "attribution_precision": round(attr_precision, 3),
                "attribution_recall": round(attr_recall, 3),
                "latency_ms": data['latency_ms'],
                "num_citations": len(data.get('citations', []))
            }
            
            return result
            
        except Exception as e:
            return {
                "question": question,
                "error": str(e),
                "latency_ms": (time.time() - start_time) * 1000
            }
    
    def evaluate_all(self, test_cases: List[Dict]) -> pd.DataFrame:
        """
        Evaluate all test cases
        """
        print(f"Evaluating {len(test_cases)} test cases...")
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"[{i}/{len(test_cases)}] {test_case['question']}")
            result = self.evaluate_single_query(test_case)
            self.results.append(result)
        
        df = pd.DataFrame(self.results)
        return df
    
    def generate_report(self, df: pd.DataFrame, output_path: str = "evaluation_report.json"):
        """
        Generate comprehensive evaluation report
        """
        # Filter out errors
        valid_df = df[~df['answer'].isna()].copy()
        
        report = {
            "summary": {
                "total_queries": len(df),
                "successful_queries": len(valid_df),
                "failed_queries": len(df) - len(valid_df),
                "avg_em_score": float(valid_df['em_score'].mean()),
                "avg_f1_score": float(valid_df['f1_score'].mean()),
                "avg_bert_f1": float(valid_df['bert_f1'].mean()),
                "avg_attribution_precision": float(valid_df['attribution_precision'].mean()),
                "avg_attribution_recall": float(valid_df['attribution_recall'].mean()),
                "avg_confidence": float(valid_df['confidence'].mean()),
                "avg_hallucination_risk": float(valid_df['hallucination_risk'].mean()),
                "avg_latency_ms": float(valid_df['latency_ms'].mean()),
                "p95_latency_ms": float(valid_df['latency_ms'].quantile(0.95)),
                "p99_latency_ms": float(valid_df['latency_ms'].quantile(0.99))
            },
            "by_answer_type": {},
            "by_question_type": {},
            "detailed_results": self.results
        }
        
        # Group by answer type
        for answer_type in valid_df['answer_type'].unique():
            subset = valid_df[valid_df['answer_type'] == answer_type]
            report["by_answer_type"][answer_type] = {
                "count": len(subset),
                "avg_em": float(subset['em_score'].mean()),
                "avg_f1": float(subset['f1_score'].mean()),
                "avg_confidence": float(subset['confidence'].mean()),
                "avg_hallucination_risk": float(subset['hallucination_risk'].mean())
            }
        
        # Group by question type
        for question_type in valid_df['question_type'].unique():
            subset = valid_df[valid_df['question_type'] == question_type]
            report["by_question_type"][question_type] = {
                "count": len(subset),
                "avg_em": float(subset['em_score'].mean()),
                "avg_f1": float(subset['f1_score'].mean()),
                "avg_bert_f1": float(subset['bert_f1'].mean())
            }
        
        # Save report
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Report saved to {output_path}")
        return report
    
    def plot_results(self, df: pd.DataFrame, output_path: str = "evaluation_plots.png"):
        """
        Generate visualization plots
        """
        valid_df = df[~df['answer'].isna()].copy()
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('RAG Chatbot Evaluation Results', fontsize=16, fontweight='bold')
        
        # 1. EM and F1 Scores
        metrics_df = valid_df[['em_score', 'f1_score', 'bert_f1']].melt(var_name='Metric', value_name='Score')
        sns.boxplot(data=metrics_df, x='Metric', y='Score', ax=axes[0, 0])
        axes[0, 0].set_title('Answer Quality Metrics')
        axes[0, 0].set_ylim(0, 1)
        
        # 2. Confidence vs Hallucination Risk
        axes[0, 1].scatter(valid_df['confidence'], valid_df['hallucination_risk'], alpha=0.6)
        axes[0, 1].set_xlabel('Confidence')
        axes[0, 1].set_ylabel('Hallucination Risk')
        axes[0, 1].set_title('Confidence vs Hallucination Risk')
        
        # 3. Attribution Precision & Recall
        attr_df = valid_df[['attribution_precision', 'attribution_recall']].melt(
            var_name='Metric', value_name='Score'
        )
        sns.boxplot(data=attr_df, x='Metric', y='Score', ax=axes[0, 2])
        axes[0, 2].set_title('Attribution Metrics')
        axes[0, 2].set_ylim(0, 1)
        
        # 4. Answer Type Distribution
        valid_df['answer_type'].value_counts().plot(kind='bar', ax=axes[1, 0])
        axes[1, 0].set_title('Answer Type Distribution')
        axes[1, 0].set_xlabel('Answer Type')
        axes[1, 0].set_ylabel('Count')
        
        # 5. Latency Distribution
        axes[1, 1].hist(valid_df['latency_ms'], bins=20, edgecolor='black')
        axes[1, 1].axvline(valid_df['latency_ms'].mean(), color='red', linestyle='--', 
                          label=f"Mean: {valid_df['latency_ms'].mean():.2f}ms")
        axes[1, 1].axvline(valid_df['latency_ms'].quantile(0.95), color='orange', linestyle='--',
                          label=f"P95: {valid_df['latency_ms'].quantile(0.95):.2f}ms")
        axes[1, 1].set_title('Latency Distribution')
        axes[1, 1].set_xlabel('Latency (ms)')
        axes[1, 1].legend()
        
        # 6. F1 Score by Question Type
        sns.boxplot(data=valid_df, x='question_type', y='f1_score', ax=axes[1, 2])
        axes[1, 2].set_title('F1 Score by Question Type')
        axes[1, 2].set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Plots saved to {output_path}")
        plt.close()

# ==================== MAIN EXECUTION ====================

def main():
    print("=" * 60)
    print("RAG CHATBOT EVALUATION")
    print("=" * 60)
    
    evaluator = RAGEvaluator(api_url="http://localhost:5001")
    
    # Run evaluation
    results_df = evaluator.evaluate_all(TEST_QUESTIONS)
    
    # Save raw results
    results_df.to_csv("evaluation_results.csv", index=False)
    print("\n✓ Raw results saved to evaluation_results.csv")
    
    # Generate report
    report = evaluator.generate_report(results_df, "evaluation_report.json")
    
    # Generate plots
    evaluator.plot_results(results_df, "evaluation_plots.png")
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total Queries: {report['summary']['total_queries']}")
    print(f"Successful: {report['summary']['successful_queries']}")
    print(f"Failed: {report['summary']['failed_queries']}")
    print(f"\nAverage EM Score: {report['summary']['avg_em_score']:.3f}")
    print(f"Average F1 Score: {report['summary']['avg_f1_score']:.3f}")
    print(f"Average BERT-F1: {report['summary']['avg_bert_f1']:.3f}")
    print(f"Average Attribution Precision: {report['summary']['avg_attribution_precision']:.3f}")
    print(f"Average Attribution Recall: {report['summary']['avg_attribution_recall']:.3f}")
    print(f"\nAverage Confidence: {report['summary']['avg_confidence']:.3f}")
    print(f"Average Hallucination Risk: {report['summary']['avg_hallucination_risk']:.3f}")
    print(f"\nAverage Latency: {report['summary']['avg_latency_ms']:.2f}ms")
    print(f"P95 Latency: {report['summary']['p95_latency_ms']:.2f}ms")
    print(f"P99 Latency: {report['summary']['p99_latency_ms']:.2f}ms")
    print("=" * 60)
    
    # Recommendations
    print("\n📊 RECOMMENDATIONS:")
    
    if report['summary']['avg_hallucination_risk'] > 0.4:
        print("⚠️  HIGH hallucination risk detected. Consider:")
        print("   - Increase similarity threshold")
        print("   - Improve prompt engineering")
        print("   - Use more structured fallback")
    
    if report['summary']['avg_attribution_recall'] < 0.7:
        print("⚠️  LOW attribution recall. Consider:")
        print("   - Increase top-k retrieval")
        print("   - Improve chunking strategy")
    
    if report['summary']['p95_latency_ms'] > 2000:
        print("⚠️  HIGH latency detected. Consider:")
        print("   - Optimize embedding inference")
        print("   - Reduce max_chunks for generation")
        print("   - Use caching")
    
    if report['summary']['avg_confidence'] < 0.6:
        print("⚠️  LOW overall confidence. Consider:")
        print("   - Expand dataset")
        print("   - Improve gazetteer")
        print("   - Fine-tune embedding model")

if __name__ == "__main__":
    main()