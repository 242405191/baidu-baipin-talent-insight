import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import MultiLabelBinarizer
from mlxtend.frequent_patterns import apriori, association_rules
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 设置中文字体
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 数据加载（正确映射列名）
# ============================================================
def load_data(file_path='2026春季《数据挖掘》考试规定动作 + 基础数据.xlsx'):
    """
    实际列名：['标题', '标题1', '标题2', '标题3', '标题4', '标题5', '内容']
    标题1 -> 部门，标题2 -> 城市
    """
    try:
        df = pd.read_excel(file_path)
        print(f"原始列名: {df.columns.tolist()}")
        
        if '标题1' in df.columns:
            df = df.rename(columns={
                '标题': '标题',
                '标题1': '部门_原始',
                '标题2': '城市_原始',
                '标题3': '类别',
                '标题4': '人数',
                '标题5': '发布时间',
                '内容': '内容'
            })
            
            # 提取部门
            def clean_dept(x):
                if pd.isna(x): return '其他'
                s = str(x)
                if 'MEG' in s: return 'MEG'
                if 'ACG' in s: return 'ACG'
                if 'IDG' in s: return 'IDG'
                if 'TPG' in s: return 'TPG'
                return '其他'
            df['部门'] = df['部门_原始'].apply(clean_dept)
            
            # 提取城市（取第一个）
            def clean_city(x):
                if pd.isna(x): return '未知'
                return str(x).split(',')[0].strip()
            df['城市'] = df['城市_原始'].apply(clean_city)
            
            print("✅ 列名映射成功")
        else:
            print("✅ 数据已是标准格式")
        
        print(f"共加载 {len(df)} 条记录")
        return df
    except FileNotFoundError:
        print(f"❌ 找不到数据文件: {file_path}")
        raise
    except Exception as e:
        print(f"❌ 加载出错: {e}")
        raise

# ============================================================
# 2. 数据预处理（含优化后的技能提取）
# ============================================================
def preprocess_data(df):
    print("\n" + "="*60)
    print("开始数据预处理...")
    
    # 删除内容为空的行
    df_clean = df.dropna(subset=['内容']).copy()
    print(f"剔除空内容后: {len(df_clean)} 条")
    
    # 文本清洗
    def clean_text(text):
        if pd.isna(text): return ""
        text = re.sub(r'[|\-—·•\n\r\t]', ' ', str(text))
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    df_clean['内容_清洗'] = df_clean['内容'].apply(clean_text)
    
    # 岗位分类
    def classify_job(title):
        if pd.isna(title): return '其他'
        t = str(title)
        if '算法' in t or '模型' in t or '机器学习' in t or '深度学习' in t or '大模型' in t:
            return '算法类'
        if '数据分析' in t or '商业分析' in t or '用户分析' in t:
            return '数据分析'
        if '数据工程' in t or '数据开发' in t or '大数据' in t or 'ETL' in t:
            return '数据研发'
        if '数据产品' in t:
            return '数据产品'
        if '数据挖掘' in t:
            return '数据挖掘'
        if '产品经理' in t or '产品运营' in t:
            return '产品运营'
        if '研发' in t or '开发' in t or '工程师' in t:
            return '技术研发'
        if '运营' in t or '市场' in t or '营销' in t:
            return '运营市场'
        return '其他'
    df_clean['岗位类别'] = df_clean['标题'].apply(classify_job)
    
    # ============================================================
    # 核心：使用正则表达式提取技能（针对SQL/Python做了强化）
    # ============================================================
    def extract_skills(text):
        if pd.isna(text):
            return []
        
        text_lower = str(text).lower()
        found = []
        
        # 技能关键词正则库（对特殊字符、大小写、空格更鲁棒）
        skill_patterns = {
            # 数据库相关 - 强化SQL匹配
            'SQL': [
                r'\bsql\b', r'mysql', r'hive', r'hql', r'postgresql', r'sqlite',
                r'结构化查询', r'数据库查询', r'sql语句', r'sql优化', r'hive sql',
                r'pl/sql', r't-sql', r'sql server'
            ],
            # Python - 强化匹配
            'Python': [
                r'\bpython\b', r'python3', r'python2', r'py\b', r'pyspark',
                r'numpy', r'pandas', r'scikit-learn', r'sklearn',
                r'python开发', r'python编程', r'python脚本', r'django', r'flask'
            ],
            # Java
            'Java': [
                r'\bjava\b', r'spring', r'maven', r'gradle', r'java开发', r'java编程',
                r'spring boot', r'spring cloud'
            ],
            # C++
            'C++': [
                r'c\+\+', r'cpp\b', r'visual c', r'c plus plus'
            ],
            # Go
            'Go': [
                r'\bgolang\b', r'go语言', r'go lang', r'gin\b', r'beego'
            ],
            # 机器学习
            '机器学习': [
                r'机器学习', r'machine learning', r'sklearn', r'scikit-learn',
                r'特征工程', r'模型训练', r'模型评估', r'ml\b'
            ],
            # 深度学习
            '深度学习': [
                r'深度学习', r'deep learning', r'神经网络', r'cnn\b', r'rnn\b',
                r'lstm\b', r'transformer', r'resnet', r'注意力机制'
            ],
            # 大模型
            '大模型': [
                r'大模型', r'llm\b', r'gpt\b', r'大语言模型', r'foundation model',
                r'bert\b', r'文心', r'千帆', r'预训练', r'微调', r'sft\b', r'rlhf', r'prompt'
            ],
            # NLP
            'NLP': [
                r'nlp\b', r'自然语言处理', r'文本挖掘', r'情感分析', r'文本分类',
                r'ner\b', r'命名实体识别', r'分词'
            ],
            # 计算机视觉
            '计算机视觉': [
                r'计算机视觉', r'cv\b', r'图像识别', r'目标检测', r'图像处理',
                r'点云', r'ocr\b', r'人脸识别', r'yolo'
            ],
            # 大数据组件
            'Spark': [r'\bspark\b', r'pyspark', r'spark sql', r'spark streaming'],
            'Hadoop': [r'\bhadoop\b', r'hdfs\b', r'yarn\b', r'mapreduce'],
            'Flink': [r'\bflink\b', r'实时计算', r'流处理'],
            'Kafka': [r'\bkafka\b', r'消息队列', r'mq\b'],
            # 可视化
            'Tableau': [
                r'\btableau\b', r'power bi', r'powerbi', r'可视化', r'数据看板',
                r'仪表盘', r'superset'
            ],
            # 数据分析
            '数据分析': [
                r'数据分析', r'数据探索', r'数据洞察', r'eda\b', r'ab实验', r'abtest',
                r'ab test', r'假设检验', r'数据驱动'
            ],
            # 数据挖掘
            '数据挖掘': [
                r'数据挖掘', r'关联规则', r'聚类', r'分类', r'预测模型', r'数据建模'
            ],
            # 强化学习
            '强化学习': [
                r'强化学习', r'reinforcement learning', r'drl\b', r'多智能体'
            ],
            # 数据治理
            '数据治理': [
                r'数据治理', r'数据质量', r'数据标准', r'元数据'
            ],
            # 云计算
            '云计算': [
                r'云计算', r'云原生', r'docker\b', r'kubernetes', r'k8s\b',
                r'微服务', r'容器'
            ],
        }
        
        for skill_name, patterns in skill_patterns.items():
            for pattern in patterns:
                try:
                    if re.search(pattern, text_lower, re.IGNORECASE):
                        found.append(skill_name)
                        break
                except:
                    continue
        
        # 去重
        seen = set()
        result = []
        for s in found:
            if s not in seen:
                seen.add(s)
                result.append(s)
        return result
    
    df_clean['技能列表'] = df_clean['内容_清洗'].apply(extract_skills)
    df_clean['技能数量'] = df_clean['技能列表'].apply(len)
    df_clean['技能文本'] = df_clean['技能列表'].apply(lambda x: ' '.join(x))
    
    # ============================================================
    # 诊断：显示成功和失败样本，验证技能提取效果
    # ============================================================
    print("\n【技能提取验证 - 成功样本】")
    success_samples = df_clean[df_clean['技能列表'].apply(lambda x: len(x) > 0)]
    if len(success_samples) > 0:
        for i, row in success_samples.head(3).iterrows():
            print(f"标题: {row['标题']}")
            print(f"技能: {row['技能列表']}")
            print("-" * 40)
    else:
        print("⚠️ 没有提取到任何技能的样本！请检查数据！")
    
    print("\n【技能提取验证 - 失败样本（用于诊断）】")
    failed_samples = df_clean[df_clean['技能列表'].apply(lambda x: len(x) == 0)]
    if len(failed_samples) > 0:
        for i, row in failed_samples.head(3).iterrows():
            print(f"标题: {row['标题']}")
            # 只显示前200字符，避免过长
            print(f"内容片段: {row['内容_清洗'][:200]}...")
            print("-" * 40)
    else:
        print("✅ 所有样本都提取到了至少一个技能！")
    
    print("预处理完成。")
    return df_clean

# ============================================================
# 3. 统计分析
# ============================================================
def statistical_analysis(df):
    print("\n" + "="*60)
    print("描述性统计分析")
    print("="*60)
    
    type_counts = df['岗位类别'].value_counts()
    print("\n【岗位类型分布】")
    print(type_counts)
    print("占比(%):")
    print((type_counts / len(df) * 100).round(1))
    
    city_counts = df['城市'].value_counts().head(8)
    print("\n【主要城市岗位数量】")
    print(city_counts)
    
    dept_counts = df['部门'].value_counts()
    print("\n【部门岗位数量】")
    print(dept_counts)
    
    all_skills = [s for sub in df['技能列表'] for s in sub]
    skill_freq = pd.Series(all_skills).value_counts()
    print("\n【技能频次 TOP15】")
    print(skill_freq.head(15))
    
    print("\n【关键技能覆盖率】")
    total = len(df)
    for skill in ['SQL', 'Python', '大模型', '机器学习', 'Java']:
        cnt = len(df[df['技能列表'].apply(lambda x: skill in x)])
        print(f"  {skill}: {cnt}/{total} = {cnt/total*100:.1f}%")
    
    return type_counts, city_counts, dept_counts, skill_freq

# ============================================================
# 4. 可视化
# ============================================================
def generate_visualizations(df, type_counts, city_counts, dept_counts, skill_freq):
    print("\n" + "="*60)
    print("生成可视化图表...")
    
    # ============================================================
    # 1. 岗位类型分布柱状图（替代饼图，9个类别柱状图更清晰）
    # ============================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # 准备数据
    job_types = type_counts.index.tolist()
    job_values = type_counts.values.tolist()
    
    # 创建颜色列表（每个柱子不同颜色）
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E',
              '#BC4B51', '#5D576B', '#F4B942', '#8CB369']
    
    bars = ax.bar(job_types, job_values, color=colors[:len(job_types)], width=0.6)
    
    ax.set_xlabel('岗位类型', fontsize=12)
    ax.set_ylabel('数量', fontsize=12)
    ax.set_title('数据岗位类型分布', fontsize=14)
    ax.set_xticklabels(job_types, rotation=45, ha='right')
    
    # 在柱顶显示数值标签
    for bar, val in zip(bars, job_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val}', ha='center', va='bottom', fontsize=10)
    
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig('job_type_bar.png', dpi=300)
    plt.close()
    print("✅ job_type_bar.png")
    
    # ============================================================
    # 2. 城市柱状图
    # ============================================================
    fig, ax = plt.subplots(figsize=(10,6))
    city_counts.head(8).plot(kind='bar', ax=ax, color='steelblue')
    ax.set_xlabel('城市'); ax.set_ylabel('岗位数量')
    ax.set_title('各城市数据岗位数量分布')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
    plt.savefig('city_bar.png', dpi=300); plt.close()
    print("✅ city_bar.png")
    
    # ============================================================
    # 3. 技能词云
    # ============================================================
    skill_text = ' '.join([s for sub in df['技能列表'] for s in sub])
    if skill_text:
        try:
            wc = WordCloud(width=800, height=400, background_color='white',
                           font_path='C:/Windows/Fonts/simhei.ttf', max_words=100)
            wc.generate(skill_text)
            fig, ax = plt.subplots(figsize=(10,5))
            ax.imshow(wc, interpolation='bilinear'); ax.axis('off')
            ax.set_title('数据岗位技能词云')
            plt.savefig('skill_wordcloud.png', dpi=300); plt.close()
            print("✅ skill_wordcloud.png")
        except:
            print("⚠️ 词云生成失败，已跳过")
    
    # ============================================================
    # 4. 技能频次条形图
    # ============================================================
    fig, ax = plt.subplots(figsize=(10,6))
    skill_freq.head(15).sort_values().plot(kind='barh', ax=ax, color='coral')
    ax.set_xlabel('出现频次'); ax.set_ylabel('技能')
    ax.set_title('数据岗位技能频次 TOP15')
    plt.savefig('skill_bar.png', dpi=300); plt.close()
    print("✅ skill_bar.png")
    
    # ============================================================
    # 5. 热力图
    # ============================================================
    try:
        dept_skills = df.groupby('部门')['技能列表'].sum()
        dept_dict = {}
        for dept, skills in dept_skills.items():
            if skills:
                dept_dict[dept] = pd.Series(skills).value_counts().head(5)
        if dept_dict:
            all_skills = sorted(set().union(*[set(v.index) for v in dept_dict.values()]))
            data = []
            depts = sorted(dept_dict.keys())
            for d in depts:
                data.append([dept_dict[d].get(s, 0) for s in all_skills])
            heat_df = pd.DataFrame(data, index=depts, columns=all_skills)
            fig, ax = plt.subplots(figsize=(12,6))
            sns.heatmap(heat_df, annot=True, fmt='d', cmap='YlOrRd', ax=ax)
            ax.set_title('各部门核心技能需求热力图')
            plt.savefig('rules_heatmap.png', dpi=300); plt.close()
            print("✅ rules_heatmap.png")
    except Exception as e:
        print(f"⚠️ 热力图生成失败: {e}")
    
    print("所有图表生成完毕。")

# ============================================================
# 5. K-Means聚类
# ============================================================
def cluster_analysis(df):
    print("\n" + "="*60)
    print("K-Means聚类分析")
    print("="*60)
    
    vectorizer = CountVectorizer(token_pattern=r'(?u)\b\w+\b')
    X = vectorizer.fit_transform(df['技能文本'])
    
    inertias = []
    for k in range(1, 10):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
    
    print("\n肘部法则数据：")
    for k, inert in zip(range(1,10), inertias):
        print(f"  K={k}: inertia={inert:.2f}")
    
    k = 3
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    df['聚类标签'] = km.fit_predict(X)
    
    print(f"\n选择 K={k}，聚类结果：")
    for cid in range(k):
        cluster_data = df[df['聚类标签'] == cid]
        n = len(cluster_data)
        skills = [s for sub in cluster_data['技能列表'] for s in sub]
        top = ', '.join(pd.Series(skills).value_counts().head(5).index.tolist()) if skills else '无'
        print(f"\n簇 {cid} (样本数: {n})")
        print(f"  核心技能: {top}")
    
    try:
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X.toarray())
        df['pca_x'] = X_pca[:, 0]; df['pca_y'] = X_pca[:, 1]
        fig, ax = plt.subplots(figsize=(10,7))
        scatter = ax.scatter(df['pca_x'], df['pca_y'], c=df['聚类标签'], cmap='viridis', alpha=0.6)
        ax.set_xlabel('主成分1'); ax.set_ylabel('主成分2')
        ax.set_title('K-Means聚类结果 PCA 降维可视化')
        plt.colorbar(scatter)
        plt.savefig('cluster_pca.png', dpi=300); plt.close()
        print("\n✅ cluster_pca.png")
    except Exception as e:
        print(f"⚠️ PCA失败: {e}")
    return df

# ============================================================
# 6. Apriori关联规则
# ============================================================
def apriori_analysis(df):
    print("\n" + "="*60)
    print("Apriori关联规则挖掘")
    print("="*60)
    
    mlb = MultiLabelBinarizer()
    skill_matrix = mlb.fit_transform(df['技能列表'])
    skill_df = pd.DataFrame(skill_matrix, columns=mlb.classes_).astype(bool)
    
    freq = apriori(skill_df, min_support=0.02, use_colnames=True)
    if freq.empty:
        print("未找到频繁项集。")
        return
    
    rules = association_rules(freq, metric="confidence", min_threshold=0.5)
    rules = rules.sort_values('lift', ascending=False)
    
    print(f"\n找到 {len(rules)} 条关联规则（支持度≥0.02，置信度≥0.5）")
    if not rules.empty:
        print("\nTOP 10 强关联规则：")
        for _, row in rules.head(10).iterrows():
            ante = ', '.join(list(row['antecedents']))
            conseq = ', '.join(list(row['consequents']))
            print(f"  {{{ante}}} → {{{conseq}}}  "
                  f"支持度={row['support']:.3f} 置信度={row['confidence']:.3f} 提升度={row['lift']:.2f}")
        
        fig, ax = plt.subplots(figsize=(8,6))
        ax.scatter(rules['support'], rules['confidence'], alpha=0.5)
        ax.set_xlabel('支持度'); ax.set_ylabel('置信度')
        ax.set_title('关联规则散点图')
        plt.savefig('rules_scatter.png', dpi=300); plt.close()
        print("✅ rules_scatter.png")
    else:
        print("未找到满足条件的强关联规则。")
    
    rules.to_csv('association_rules.csv', index=False)
    print("✅ 关联规则已保存至 association_rules.csv")
    return rules

# ============================================================
# 7. 主程序入口
# ============================================================
def main():
    print("="*60)
    print("《数据挖掘》期末技术报告 - 配套代码（最终稳定版）")
    print("="*60)
    
    try:
        df_raw = load_data('2026春季《数据挖掘》考试规定动作 + 基础数据.xlsx')
        df_clean = preprocess_data(df_raw)
        type_counts, city_counts, dept_counts, skill_freq = statistical_analysis(df_clean)
        generate_visualizations(df_clean, type_counts, city_counts, dept_counts, skill_freq)
        df_clean = cluster_analysis(df_clean)
        rules = apriori_analysis(df_clean)
        
        print("\n" + "="*60)
        print("✅ 所有分析完成！生成文件列表：")
        print("  - job_type_bar.png（岗位类型分布柱状图）")
        print("  - city_bar.png, skill_wordcloud.png")
        print("  - skill_bar.png, rules_heatmap.png, cluster_pca.png, rules_scatter.png")
        print("  - association_rules.csv")
        print("="*60)
    except FileNotFoundError:
        print("\n❌ 错误：找不到数据文件！")
        print("请确保 '2026春季《数据挖掘》考试规定动作 + 基础数据.xlsx' 放在当前目录。")
    except Exception as e:
        print(f"\n❌ 程序运行出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()