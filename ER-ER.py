import igraph as ig
import numpy as np
import random
import matplotlib.pyplot as plt
import csv
import os



def create_social(coupling_type):
    G1 = ig.Graph.Read_Edgelist("facebook_combined.txt", directed=False)
    G2 = ig.Graph.Read_Edgelist("facebook_combined.txt", directed=False)
    n = G1.vcount()
    coupling_edges = []

    if coupling_type == 'random':
        nodes_G2 = list(range(n))
        np.random.shuffle(nodes_G2)
        coupling_edges = [(i, nodes_G2[i]) for i in range(n)]

    elif coupling_type == 'assortative':
        # 按度从低到高排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)  # 从低到高
        sorted_G2 = np.argsort(deg_G2)  # 从低到高
        # 一一对应
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    elif coupling_type == 'disassortative':
        # 按度排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)      # 从低到高
        sorted_G2 = np.argsort(deg_G2)[::-1]  # 从高到低
        # 高度节点连接低度节点
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]


    return G1, G2, coupling_edges

def create_real_network(file_path, coupling_type):
    # 1. 读取边列表，跳过注释行
    edges = []
    with open(file_path, "r") as f:
        for line in f:
            if line.startswith("#"):  # 跳过注释
                continue
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            u, v = parts[0], parts[1]   # 只取前两个字段
            edges.append((u, v))

    # 2. 构建两个相同的网络
    G1 = ig.Graph.TupleList(edges, directed=False)
    G2 = ig.Graph.TupleList(edges, directed=False)
    n = G1.vcount()

    # 3. 构建耦合边
    coupling_edges = []
    if coupling_type == 'random':
        nodes_G2 = list(range(n))
        np.random.shuffle(nodes_G2)
        coupling_edges = [(i, nodes_G2[i]) for i in range(n)]

    elif coupling_type == 'assortative':
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)  # 从低到高
        sorted_G2 = np.argsort(deg_G2)  # 从低到高
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    elif coupling_type == 'disassortative':
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)       # 从低到高
        sorted_G2 = np.argsort(deg_G2)[::-1] # 从高到低
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    else:
        raise ValueError("Unknown coupling_type: choose 'random', 'assortative', or 'disassortative'")
    return G1, G2, coupling_edges

def create_ba_forestfire(n, m, f_forward, f_backward, coupling_type):
    #ff_forward: Forest Fire 模型中的前向烧灼概率
    #ff_backward: Forest Fire 模型中的反向烧灼概率

    # 第一层：BA 网络
    G1 = ig.Graph.Barabasi(n=n, m=m, directed=False)

    # 第二层：Forest Fire 网络
    G2 = ig.Graph.Forest_Fire(n=n, fw_prob=f_forward, bw_factor=f_backward,directed=False)
    # 层间连接方式
    coupling_edges = []
    if coupling_type == 'random':
        nodes_G2 = list(range(n))
        np.random.shuffle(nodes_G2)
        coupling_edges = [(i, nodes_G2[i]) for i in range(n)]

    elif coupling_type == 'assortative':
        # 按度从低到高排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)  # 从低到高
        sorted_G2 = np.argsort(deg_G2)  # 从低到高
        # 一一对应
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    elif coupling_type == 'disassortative':
        # 按度排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)      # 从低到高
        sorted_G2 = np.argsort(deg_G2)[::-1]  # 从高到低
        # 高度节点连接低度节点
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]


    return G1, G2, coupling_edges

def create_ba_ba(n, m, coupling_type):
    #n: 节点数
    #m: 每个新节点连接的边数（BA模型参数）
    # 创建两个 BA 网络
    G1 = ig.Graph.Barabasi(n=n, m=m, directed=False)
    G2 = ig.Graph.Barabasi(n=n, m=m, directed=False)

    # 层间连接
    coupling_edges = []

    if coupling_type == 'random':
        nodes_G2 = list(range(n))
        np.random.shuffle(nodes_G2)
        coupling_edges = [(i, nodes_G2[i]) for i in range(n)]

    elif coupling_type == 'assortative':
        # 按度从低到高排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)  # 从低到高
        sorted_G2 = np.argsort(deg_G2)  # 从低到高
        # 一一对应
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    elif coupling_type == 'disassortative':
        # 按度排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)      # 从低到高
        sorted_G2 = np.argsort(deg_G2)[::-1]  # 从高到低
        # 高度节点连接低度节点
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]


    return G1, G2, coupling_edges

def create_er_community_er(n, p,coupling_type,p_intra, p_inter ,num_communities):
    G1 = ig.Graph.Erdos_Renyi(n, p)
    
    # 使用SBM（随机块模型）创建社区结构
    matrix = np.zeros((num_communities, num_communities))
    np.fill_diagonal(matrix, p_intra)  
    for i in range(num_communities):
        for j in range(i + 1, num_communities):
            matrix[i, j] = p_inter
            matrix[j, i] = p_inter
    #解决不能整除的情况
    community_sizes = [n // num_communities] * num_communities
    remainder = n % num_communities
    for i in range(remainder):
        community_sizes[i] += 1
    
    # 生成SBM图
    G2 = ig.Graph.SBM(n, matrix, community_sizes)

    coupling_edges = []
    if coupling_type == 'random':
        nodes_G2 = list(range(n))
        np.random.shuffle(nodes_G2)
        coupling_edges = [(i, nodes_G2[i]) for i in range(n)]
    elif coupling_type == 'assortative':
        # 按度从低到高排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)  # 从低到高
        sorted_G2 = np.argsort(deg_G2)  # 从低到高
        # 一一对应
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    elif coupling_type == 'disassortative':
        # 按度排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)      # 从低到高
        sorted_G2 = np.argsort(deg_G2)[::-1]  # 从高到低
        # 高度节点连接低度节点
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    return G1, G2, coupling_edges


def create_er_er(n, p, coupling_type):
   
    # 创建两个ER随机网络
    G1 = ig.Graph.Erdos_Renyi(n, p)
    G2 = ig.Graph.Erdos_Renyi(n, p)
    
    # 层间随机连接
    coupling_edges = []
    
    if coupling_type == 'random':
        # 随机配对节点(先打乱然后按顺序配对)
        nodes_G2 = list(range(n))
        np.random.shuffle(nodes_G2)
        coupling_edges = [(i, nodes_G2[i]) for i in range(n)]
    
    elif coupling_type == 'assortative':
        # 按度从低到高排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)  # 从低到高
        sorted_G2 = np.argsort(deg_G2)  # 从低到高
        # 一一对应
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    elif coupling_type == 'disassortative':
        # 按度排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)      # 从低到高
        sorted_G2 = np.argsort(deg_G2)[::-1]  # 从高到低
        # 高度节点连接低度节点
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    return G1, G2, coupling_edges

def create_commu_er_ba(n, m, coupling_type,p_intra, p_inter, num_communities):
    # 第一层：社区结构网络（SBM）
    matrix = np.zeros((num_communities, num_communities))
    np.fill_diagonal(matrix, p_intra)
    for i in range(num_communities):
        for j in range(i + 1, num_communities):
            matrix[i, j] = p_inter
            matrix[j, i] = p_inter

    # 处理社区大小不整除的情况
    community_sizes = [n // num_communities] * num_communities
    remainder = n % num_communities
    for i in range(remainder):
        community_sizes[i] += 1

    G1 = ig.Graph.SBM(n, matrix, community_sizes)

    # 第二层：BA 网络
    G2 = ig.Graph.Barabasi(n=n, m=m, directed=False)

    # 层间连接方式
    coupling_edges = []

    if coupling_type == 'random':
        nodes_G2 = list(range(n))
        np.random.shuffle(nodes_G2)
        coupling_edges = [(i, nodes_G2[i]) for i in range(n)]

    elif coupling_type == 'assortative':
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)  # 从低到高
        sorted_G2 = np.argsort(deg_G2)  # 从低到高
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    elif coupling_type == 'disassortative':
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)       # 从低到高
        sorted_G2 = np.argsort(deg_G2)[::-1] # 从高到低
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    return G1, G2, coupling_edges



def create_er_ba(n, p, m, coupling_type):
    G1 = ig.Graph.Erdos_Renyi(n=n, p=p)
    G2 = ig.Graph.Barabasi(n=n, m=m, directed=False)

    # 层间连接
    coupling_edges = []

    if coupling_type == 'random':
        # 随机配对节点
        nodes_G2 = list(range(n))
        np.random.shuffle(nodes_G2)
        coupling_edges = [(i, nodes_G2[i]) for i in range(n)]

    elif coupling_type == 'assortative':
        # 按度从低到高排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)  # 从低到高
        sorted_G2 = np.argsort(deg_G2)  # 从低到高
        # 一一对应
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    elif coupling_type == 'disassortative':
        # 按度排序
        deg_G1 = np.array(G1.degree())
        deg_G2 = np.array(G2.degree())
        sorted_G1 = np.argsort(deg_G1)       # 从低到高
        sorted_G2 = np.argsort(deg_G2)[::-1] # 从高到低
        # 高度节点连接低度节点
        coupling_edges = [(int(sorted_G1[i]), int(sorted_G2[i])) for i in range(n)]

    return G1, G2, coupling_edges

def percolation(G1, G2, coupling_edges, p_remain, f):

    n = len(coupling_edges)
    dep_in_cluster = False
    only_small_cluster = False
    # 创建网络副本便于后续删除操作
    g1 = G1.copy()
    g2 = G2.copy()

    alive_g1 = set(range(n))  # 第一层存活节点
    alive_g2 = set(range(n))  # 第二层存活节点
        
    # 把coupling_edges的列表映射成字典 便于后续删除
    coupling_map1 = dict(coupling_edges)
    coupling_map2 = {v: k for k, v in coupling_map1.items()}

    #print("1-p_remain")
    #print(1-p_remain)

    protected_g1 = set(random.sample(range(n), int(f * n)))
    protected_g2 = set(random.sample(range(n), int(f * n)))
    # 步骤1: 随机删除网络中所有节点的 1-p 比例
    total_nodes = []
    
    total_nodes.extend([(0, node) for node in g1.vs.indices])  # (层号, 节点编号)
    total_nodes.extend([(1, node) for node in g2.vs.indices])
    
    num_to_remove = int(len(total_nodes) * (1 - p_remain))
    nodes_to_remove = random.sample(total_nodes, num_to_remove)
    
    for layer, node in nodes_to_remove:
            if layer == 0 and node in alive_g1:
                alive_g1.remove(node)
            elif layer == 1 and node in alive_g2:
                alive_g2.remove(node)

    #print("afetr deleting randomly")
    #print(alive_g1)
    #print(alive_g2)

    j = 0

    # 步骤2: 迭代删除过程 思路：找到依赖节点已经不存在的节点 删除（这里很巧妙）
    while True:
        to_remove_g1 = set()
        to_remove_g2 = set()

        # 第一层
        for node in list(alive_g1):
            if node in protected_g1: 
                continue
            if node in coupling_map1:
                dep_node = coupling_map1[node]
                if dep_node not in alive_g2:
                    to_remove_g1.add(node)

        # 第二层
        for node in list(alive_g2):
            if node in protected_g2:  
                continue
            if node in coupling_map2:
                dep_node = coupling_map2[node]
                if dep_node not in alive_g1:
                    to_remove_g2.add(node)

        alive_g1 -= to_remove_g1
        alive_g2 -= to_remove_g2

        if not to_remove_g1 and not to_remove_g2:
            break
            
        j=j+1
        #print("迭代次数："+str(j))
        #print(alive_g1)
        #print(alive_g2)
    protected_g1 = protected_g1 & alive_g1
    protected_g2 = protected_g2 & alive_g2
    # 步骤3: 从原始网络中提取子图来计算Xn, Zn
    
    avg_g1 = np.mean(G1.degree())
    avg_g2 = np.mean(G2.degree())

    g1_sub = g1.subgraph(list(alive_g1)) if alive_g1 else ig.Graph()
    g1_sub.vs["name"] = [g1.vs[idx].index for idx in alive_g1]
    g2_sub = g2.subgraph(list(alive_g2)) if alive_g2 else ig.Graph()
    g2_sub.vs["name"] = [g2.vs[idx].index for idx in alive_g2]
    #计算Zn
    comps_g1 = [comp for comp in g1_sub.connected_components() if len(comp) > 1]
    comps_g2 = [comp for comp in g2_sub.connected_components() if len(comp) > 1]

    nodes_in_comps_g1 = set(v for comp in comps_g1 for v in comp)
    nodes_in_comps_g2 = set(v for comp in comps_g2 for v in comp)

    # 普通节点满足跨层依赖条件的数量
    Zn1_weighted = 0
    for v in nodes_in_comps_g1: #这里遍历节点近似了p（kn）
        node_id = g1_sub.vs[v].index
        if node_id in protected_g1:
            continue
        dep_node = coupling_map1[node_id]
        if dep_node in alive_g2:
            try:
                dep_idx = g2_sub.vs.indices.index(dep_node)
            except ValueError:
                continue
            if dep_idx in nodes_in_comps_g2:
                deg = G1.degree(node_id)
                Zn1_weighted += deg / avg_g1

    Zn2_weighted = 0
    for v in nodes_in_comps_g2:
        node_id = g2_sub.vs[v].index
        if node_id in protected_g2:
            continue
        dep_node = coupling_map2[node_id]
        if dep_node in alive_g1:
            try:
                dep_idx = g1_sub.vs.indices.index(dep_node)
            except ValueError:
                continue
            if dep_idx in nodes_in_comps_g1:
                deg = G2.degree(node_id)
                Zn2_weighted += deg / avg_g2

    # Zn = 保护节点 + 加权普通节点
    Zn1 = (len(protected_g1) + Zn1_weighted) / n
    Zn2 = (len(protected_g2) + Zn2_weighted) / n

    #计算Xn
    giant_g1_nodes = {v["name"] for v in g1_sub.connected_components().giant().vs}
    giant_g2_nodes = {v["name"] for v in g2_sub.connected_components().giant().vs}

    #print("giant_g1_nodes:"+str(giant_g1_nodes))
    #print("giant_g2_nodes:"+str(giant_g2_nodes))

    

    #print("protected_g1:"+str(protected_g1))
    #print("protected_g2:"+str(protected_g2))

    Xn1_protected_sum = 0
    Xn1_normal_sum = 0

    for v in range(g1_sub.vcount()):
        node_id = g1_sub.vs[v].index
        deg = G1.degree(node_id)
        if deg == 0:
            continue
        weight = deg / avg_g1

        in_giant = v in giant_g1_nodes

    # 保护节点
        if node_id in protected_g1:
            if in_giant:
                Xn1_protected_sum += weight
        else:
        # 脆弱节点
            dep_node = coupling_map1[node_id]
            if dep_node in alive_g2:
                try:
                    dep_idx = g2_sub.vs.indices.index(dep_node)
                except ValueError:
                    continue
                dep_in_giant = dep_idx in giant_g2_nodes
                dep_in_cluster = dep_idx in nodes_in_comps_g2

                # 跨层条件：依赖节点必须在最大簇（剔除只连小簇）
                # 只连到小簇
                only_small_cluster = dep_in_cluster and not dep_in_giant

            # 跨层条件：Z 条件成立且不是只连小簇
            if dep_in_cluster and not only_small_cluster:
                if in_giant:  # 本层 X 条件
                    Xn1_normal_sum += weight
        #print("Xn1_protected_sum:"+str(Xn1_protected_sum))
        #print("Xn2_protected_sum:"+str(Xn1_normal_sum))
    
    Xn2_protected_sum = 0
    Xn2_normal_sum = 0

    for v in range(g2_sub.vcount()):
        node_id = g2_sub.vs[v].index
        deg = G2.degree(node_id)
        if deg == 0:
            continue
        weight = deg / avg_g2

        in_giant = v in giant_g2_nodes

    # 保护节点
        if node_id in protected_g2:
            if in_giant:
                Xn2_protected_sum += weight
        else:
        # 脆弱节点
            dep_node = coupling_map2[node_id]
            if dep_node in alive_g1:
                try:
                    dep_idx = g1_sub.vs.indices.index(dep_node)
                except ValueError:
                    continue
                dep_in_giant = dep_idx in giant_g1_nodes
                dep_in_cluster = dep_idx in nodes_in_comps_g1

                if dep_in_giant:
                    if in_giant:
                        Xn2_normal_sum += weight

    # 合并贡献
    Xn1 = p_remain * (f * Xn1_protected_sum / n + (1 - f) *  Xn1_normal_sum / n ) 
    Xn2 = p_remain * (f * Xn2_protected_sum / n + (1 - f) * Xn2_normal_sum / n)


    return (Xn1, Xn2), (Zn1, Zn2)



import matplotlib.pyplot as plt

def plot_results(p_values, 
                 X1_mean, X2_mean, Z1_mean, Z2_mean, 
                 X1_std=None, X2_std=None, Z1_std=None, Z2_std=None,
                 title='Percolation Results',epsilon=5e-3):
    deletion_rates = [1 - p for p in p_values]

    plt.figure(figsize=(10, 6))

    
    plt.plot(deletion_rates, X1_mean, label='X1 (Layer 1)', marker='o', color='blue', linestyle='-')
    plt.plot(deletion_rates, X2_mean, label='X2 (Layer 2)', marker='s', color='red', linestyle='-')
    plt.plot(deletion_rates, Z1_mean, label='Z1 (Layer 1)', marker='o', color='blue', linestyle='--')
    plt.plot(deletion_rates, Z2_mean, label='Z2 (Layer 2)', marker='s', color='red', linestyle='--')

    # 阈值线
    threshold = None
    for i in range(len(deletion_rates)):
        if X1_mean[i] <= epsilon or X2_mean[i] <= epsilon:
            threshold = deletion_rates[i]
            break
    if threshold is not None:
        plt.axvline(x=threshold, color='purple', linestyle=':', alpha=0.7,
                    label=f'Threshold (X1 or X2) ≈ {threshold:.2f}')

    # 坐标轴标签和标题字体放大
    plt.xlabel('1 - p (Node deletion ratio)', fontsize=20)
    plt.ylabel('Fraction of nodes', fontsize=20)


    # 坐标轴刻度字体放大
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.title(title, fontsize=22)

    # 图例字体放大
    plt.legend(loc='upper right', fontsize=18)

    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_results2(p_values, 
                 X1_mean, X2_mean, Z1_mean, Z2_mean, 
                 X1_std=None, X2_std=None, Z1_std=None, Z2_std=None,
                 title='Percolation Results', epsilon=5e-3):
    deletion_rates = [1 - p for p in p_values]

    plt.figure(figsize=(10, 6))
    
    #color1 = 'purple'       # 第一层：深紫色
    #color2 = 'goldenrod'    # 第二层：金棕色
  
    color1 = 'green'
    color2 = 'orange'
    plt.plot(deletion_rates, X1_mean, label='X1 (Layer 1)', 
            marker='o', color=color1, linestyle='-')
    plt.plot(deletion_rates, X2_mean, label='X2 (Layer 2)', 
            marker='s', color=color2, linestyle='-')
    plt.plot(deletion_rates, Z1_mean, label='Z1 (Layer 1)', 
            marker='o', color=color1, linestyle='--')
    plt.plot(deletion_rates, Z2_mean, label='Z2 (Layer 2)', 
            marker='s', color=color2, linestyle='--')

    # 阈值线
    threshold = None
    for i in range(len(deletion_rates)):
        if X1_mean[i] <= epsilon or X2_mean[i] <= epsilon:
            threshold = deletion_rates[i]
            break
    if threshold is not None:
        plt.axvline(x=threshold, color='#1f77b4', linestyle=':', alpha=0.7,
                    label=f'Threshold (X1 or X2) ≈ {threshold:.2f}')

    # 坐标轴与标题
    plt.xlabel('1 - p (Node deletion ratio)', fontsize=20)
    plt.ylabel('Fraction of nodes', fontsize=20)
    plt.title(title, fontsize=22)

    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.legend(loc='upper right', fontsize=18)

    plt.grid(True)
    plt.tight_layout()
    plt.show()




def coupling_degree_r(G1, G2, coupling_edges):
    # 获取两层的度序列
    d1 = np.array(G1.degree())
    d2 = np.array(G2.degree())
    # 按耦合边提取对应节点的度
    x = np.array([d1[i] for i, j in coupling_edges], dtype=float)
    y = np.array([d2[j] for i, j in coupling_edges], dtype=float)
    # 计算皮尔逊相关系数
    r = np.corrcoef(x, y)[0, 1]
    return r

def main():
    n_er =10000  # 节点数 10000 26475
    p = 0.001  # 0.001   0.000305         # ER图的边连接概率
    f = 0.3             # 受保护节点比例
    coupling_type = 'assortative'       # 层间连接方式
    p_values = np.linspace(1.0, 0.1, 20)  # 不同的保留比例，0.1到1，一共20个值
    num_runs = 5

    n_ba = 5000 # 5000 26475
    m_ba = 3 # 3 4
    f_forward = 0.35
    f_backward= 0.2
    
    X1_mean, X2_mean, Z1_mean, Z2_mean = [], [], [], []
    X1_std, X2_std, Z1_std, Z2_std = [], [], [], []

    #G1, G2, coupling_edges = create_er_community_er(n_er,p,coupling_type,p_intra=0.002,p_inter=0.0002,num_communities=5)
    #G1, G2, coupling_edges = create_er_er(n_er,p,coupling_type)
    #G1, G2, coupling_edges = create_ba_ba(n_ba, m_ba, coupling_type)
    #G1, G2, coupling_edges = create_ba_forestfire(n_ba, m_ba, f_forward, f_backward, coupling_type)
    #G1, G2, coupling_edges = create_er_ba(n_ba, p, m_ba, coupling_type)
    G1, G2, coupling_edges= create_commu_er_ba(n_ba , m_ba, coupling_type,p_intra=0.002, p_inter=0.0002, num_communities=5)
    #G1, G2, coupling_edges=create_real_network("as-caida20071105.txt",coupling_type)
    
    rho = coupling_degree_r(G1, G2, coupling_edges)
    print(f"跨层度相关系数 ρ = {rho:.4f}")
        
    for p_remain in p_values:
        X1_runs, X2_runs, Z1_runs, Z2_runs = [], [], [], []
        for _ in range(num_runs):
            (X1, X2), (Z1, Z2) = percolation(G1, G2, coupling_edges, p_remain, f)
            X1_runs.append(X1)
            X2_runs.append(X2)
            Z1_runs.append(Z1)
            Z2_runs.append(Z2)

        # 取平均值
        X1_mean.append(np.mean(X1_runs))
        X2_mean.append(np.mean(X2_runs))
        Z1_mean.append(np.mean(Z1_runs))
        Z2_mean.append(np.mean(Z2_runs))

        # 取标准差
        X1_std.append(np.std(X1_runs))
        X2_std.append(np.std(X2_runs))
        Z1_std.append(np.std(Z1_runs))
        Z2_std.append(np.std(Z2_runs))

    # 保存数据到 CSV 文件
    deletion_rates = [1 - p for p in p_values]
    output_path = 'percolation_results.csv'
    with open(output_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['1 - p', 'X1_mean', 'X2_mean', 'Z1_mean', 'Z2_mean',
                         'X1_std', 'X2_std', 'Z1_std', 'Z2_std'])
        for i in range(len(p_values)):
            writer.writerow([deletion_rates[i], X1_mean[i], X2_mean[i], Z1_mean[i], Z2_mean[i],
                             X1_std[i], X2_std[i], Z1_std[i], Z2_std[i]])
    print(f'数据已保存到：{os.path.abspath(output_path)}')

    
    plot_results2(p_values, 
                 X1_mean, X2_mean, Z1_mean, Z2_mean, 
                 X1_std, X2_std, Z1_std, Z2_std,
                 title=f'Percolation Result')


if __name__ == '__main__':
    main()
