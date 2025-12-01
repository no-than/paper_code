import igraph as ig
import matplotlib.pyplot as plt
import numpy as np

# 创建图形
fig = plt.figure(figsize=(16, 7))

# ========== 左图：原始多层社交网络 ==========
ax1 = plt.subplot(121)
ax1.set_title('多层社交网络 (Multi-layer Social Network)', 
              fontsize=14, fontweight='bold', pad=20)

# 定义三层网络的节点
layer1_nodes = ['A', 'B', 'C']
layer2_nodes = ['D', 'E', 'F', 'G', 'H']
layer3_nodes = ['I', 'J', 'K', 'L', 'M', 'N']
all_nodes = layer1_nodes + layer2_nodes + layer3_nodes

# 创建节点位置（三层圆形布局）
pos_multi = {}
for i, node in enumerate(layer1_nodes):
    angle = 2 * np.pi * i / len(layer1_nodes)
    pos_multi[node] = (np.cos(angle) * 0.5, np.sin(angle) * 0.5)

for i, node in enumerate(layer2_nodes):
    angle = 2 * np.pi * i / len(layer2_nodes)
    pos_multi[node] = (np.cos(angle) * 1.5, np.sin(angle) * 1.5)

for i, node in enumerate(layer3_nodes):
    angle = 2 * np.pi * i / len(layer3_nodes)
    pos_multi[node] = (np.cos(angle) * 2.5, np.sin(angle) * 2.5)

# 边列表
edges_list = [
    ('A', 'B'), ('B', 'C'), ('C', 'A'),
    ('A', 'D'), ('A', 'E'), ('B', 'F'), ('B', 'G'), ('C', 'H'),
    ('D', 'E'), ('F', 'G'),
    ('D', 'I'), ('E', 'J'), ('F', 'K'), ('G', 'L'), ('H', 'M'), ('H', 'N'),
    ('I', 'J'), ('K', 'L')
]

# 绘制边
for edge in edges_list:
    x = [pos_multi[edge[0]][0], pos_multi[edge[1]][0]]
    y = [pos_multi[edge[0]][1], pos_multi[edge[1]][1]]
    ax1.plot(x, y, 'b-', alpha=0.3, linewidth=1)

# 绘制节点
for node in layer1_nodes:
    circle = plt.Circle(pos_multi[node], 0.25, color='#1f77b4', alpha=0.8, zorder=3)
    ax1.add_patch(circle)
    ax1.text(pos_multi[node][0], pos_multi[node][1], node, 
             ha='center', va='center', color='white', fontweight='bold', fontsize=11)

for node in layer2_nodes:
    circle = plt.Circle(pos_multi[node], 0.2, color='#4a90d9', alpha=0.8, zorder=3)
    ax1.add_patch(circle)
    ax1.text(pos_multi[node][0], pos_multi[node][1], node, 
             ha='center', va='center', color='white', fontweight='bold', fontsize=10)

for node in layer3_nodes:
    circle = plt.Circle(pos_multi[node], 0.15, color='#7fb3e8', alpha=0.8, zorder=3)
    ax1.add_patch(circle)
    ax1.text(pos_multi[node][0], pos_multi[node][1], node, 
             ha='center', va='center', color='white', fontweight='bold', fontsize=9)

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#1f77b4', label='核心层'),
    Patch(facecolor='#4a90d9', label='中间层'),
    Patch(facecolor='#7fb3e8', label='外围层')
]
ax1.legend(handles=legend_elements, loc='upper right', fontsize=10)
ax1.set_xlim(-3, 3)
ax1.set_ylim(-3, 3)
ax1.set_aspect('equal')
ax1.axis('off')

# ========== 右图：igraph 网络模型 ==========
ax2 = plt.subplot(122)
ax2.set_title('网络模型 - 图结构 (igraph)', 
              fontsize=14, fontweight='bold', pad=20)

# 创建 igraph 图
g = ig.Graph()
g.add_vertices(len(all_nodes))
g.vs["name"] = all_nodes

# 添加边
edges_idx = [(all_nodes.index(e[0]), all_nodes.index(e[1])) for e in edges_list]
g.add_edges(edges_idx)

# 计算布局
layout = g.layout_fruchterman_reingold(niter=500)
coords = np.array(layout.coords)

# 归一化坐标
coords = (coords - coords.min(axis=0)) / (coords.max(axis=0) - coords.min(axis=0))
coords = coords * 4 - 2  # 缩放到 -2 到 2

# 手动绘制边
for edge in g.es:
    source, target = edge.tuple
    x = [coords[source][0], coords[target][0]]
    y = [coords[source][1], coords[target][1]]
    ax2.plot(x, y, 'gray', alpha=0.4, linewidth=1.5, zorder=1)

# 手动绘制节点
for i, node in enumerate(all_nodes):
    if node in layer1_nodes:
        color, size = '#1f77b4', 0.3
    elif node in layer2_nodes:
        color, size = '#4a90d9', 0.23
    else:
        color, size = '#7fb3e8', 0.16
    
    circle = plt.Circle((coords[i][0], coords[i][1]), size, 
                        color=color, alpha=0.9, zorder=3)
    ax2.add_patch(circle)
    ax2.text(coords[i][0], coords[i][1], node, 
             ha='center', va='center', color='white', 
             fontweight='bold', fontsize=10, zorder=4)

# 添加统计信息
stats_text = f'节点数: {g.vcount()}\n'
stats_text += f'边数: {g.ecount()}\n'
stats_text += f'平均度: {np.mean(g.degree()):.2f}\n'
stats_text += f'密度: {g.density():.3f}'
ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes, 
         fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

ax2.set_xlim(-2.5, 2.5)
ax2.set_ylim(-2.5, 2.5)
ax2.set_aspect('equal')
ax2.axis('off')

plt.tight_layout()
plt.savefig('social_network_igraph.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ 使用 igraph 绘制完成！")
print(f"✓ 节点数: {g.vcount()}, 边数: {g.ecount()}")
print(f"✓ 平均度: {np.mean(g.degree()):.2f}")
