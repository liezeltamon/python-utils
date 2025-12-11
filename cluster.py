import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import warnings
import os
from pathlib import Path
warnings.filterwarnings('ignore')


def cluster_cells(
    data,
    markers,
    methods=['kmeans', 'hierarchical'],
    n_clusters=4,
    out_dir='clustering_results',
    dbscan_eps=0.5,
    dbscan_min_samples=5,
    gmm_covariance_type='full',
    plot_formats=['png'],
    dpi=300,
    figsize_2d=(18, 12),
    figsize_3d=(16, 6),
    figsize_heatmap=(14, 5),
    optimize_k=True,
    k_range=None,
    random_state=42
):
    """
    Cluster cells based on marker expression and generate comprehensive visualizations.
    
    Parameters:
    -----------
    data : pandas.DataFrame
        DataFrame with cells as rows and markers as columns (obs x markers)
    markers : list
        List of marker names to use for clustering (must be columns in data)
    methods : list, default=['kmeans', 'hierarchical']
        Clustering methods to use. Options: 'kmeans', 'hierarchical', 'dbscan', 'gmm'
    n_clusters : int, default=4
        Number of clusters for methods that require it (kmeans, hierarchical, gmm)
    out_dir : str, default='clustering_results'
        Output directory for plots and results
    dbscan_eps : float, default=0.5
        Epsilon parameter for DBSCAN
    dbscan_min_samples : int, default=5
        Minimum samples parameter for DBSCAN
    gmm_covariance_type : str, default='full'
        Covariance type for Gaussian Mixture Model ('full', 'tied', 'diag', 'spherical')
    plot_formats : list, default=['png']
        File formats for saving plots (e.g., ['png', 'pdf', 'svg'])
    dpi : int, default=300
        DPI for saved figures
    figsize_2d : tuple, default=(18, 12)
        Figure size for 2D scatter plots
    figsize_3d : tuple, default=(16, 6)
        Figure size for 3D scatter plots
    figsize_heatmap : tuple, default=(14, 5)
        Figure size for heatmap plots
    optimize_k : bool, default=True
        Whether to optimize number of clusters (only for kmeans)
    k_range : range or None, default=None
        Range of k values to test. If None, uses range(2, 11)
    random_state : int, default=42
        Random state for reproducibility
    
    Returns:
    --------
    results : dict
        Dictionary containing:
        - 'data': DataFrame with original data and cluster assignments
        - 'cluster_profiles': Dictionary of cluster mean profiles for each method
        - 'metrics': Dictionary of clustering quality metrics for each method
        - 'models': Dictionary of fitted clustering models
    """
    
    # Create output directory
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    # Validate inputs
    available_methods = ['kmeans', 'hierarchical', 'dbscan', 'gmm']
    for method in methods:
        if method not in available_methods:
            raise ValueError(f"Method '{method}' not recognized. Available: {available_methods}")
    
    # Check markers exist in data
    missing_markers = [m for m in markers if m not in data.columns]
    if missing_markers:
        raise ValueError(f"Markers not found in data: {missing_markers}")
    
    # Prepare clustering data
    clustering_data = data[markers].copy()
    
    # Remove NaN and infinite values
    print(f"Original data shape: {clustering_data.shape}")
    print(f"NaN values: {clustering_data.isna().sum().sum()}")
    print(f"Infinite values: {np.isinf(clustering_data).sum().sum()}")
    
    clustering_data = clustering_data.replace([np.inf, -np.inf], np.nan).dropna()
    print(f"Cleaned data shape: {clustering_data.shape}")
    print(f"Markers used: {markers}\n")
    
    # Initialize results dictionary
    results = {
        'data': clustering_data.copy(),
        'cluster_profiles': {},
        'metrics': {},
        'models': {}
    }
    
    # Set k_range for optimization
    if k_range is None:
        k_range = range(2, 11)
    
    # ========================================================================
    # K-means Clustering
    # ========================================================================
    if 'kmeans' in methods:
        print("="*80)
        print("K-MEANS CLUSTERING")
        print("="*80)
        
        if optimize_k and len(markers) <= 10:  # Only optimize for reasonable dimensions
            print("Optimizing number of clusters...")
            inertias = []
            silhouette_scores = []
            
            for k in k_range:
                kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
                labels = kmeans.fit_predict(clustering_data[markers])
                inertias.append(kmeans.inertia_)
                silhouette_scores.append(silhouette_score(clustering_data[markers], labels))
            
            # Plot optimization curves
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            axes[0].plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
            axes[0].set_xlabel('Number of Clusters (k)', fontsize=12)
            axes[0].set_ylabel('Inertia', fontsize=12)
            axes[0].set_title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            axes[1].plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
            axes[1].set_xlabel('Number of Clusters (k)', fontsize=12)
            axes[1].set_ylabel('Silhouette Score', fontsize=12)
            axes[1].set_title('Silhouette Score vs Number of Clusters', fontsize=14, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            for fmt in plot_formats:
                plt.savefig(f"{out_dir}/kmeans_optimization.{fmt}", dpi=dpi, bbox_inches='tight')
            plt.show()
        
        # Perform final clustering
        print(f"Performing K-means with k={n_clusters}")
        kmeans_model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
        kmeans_labels = kmeans_model.fit_predict(clustering_data[markers])
        
        clustering_data['kmeans'] = kmeans_labels
        results['models']['kmeans'] = kmeans_model
        
        # Calculate metrics
        results['metrics']['kmeans'] = {
            'silhouette': silhouette_score(clustering_data[markers], kmeans_labels),
            'davies_bouldin': davies_bouldin_score(clustering_data[markers], kmeans_labels),
            'calinski_harabasz': calinski_harabasz_score(clustering_data[markers], kmeans_labels),
            'inertia': kmeans_model.inertia_
        }
        
        print(f"Cluster distribution:\n{pd.Series(kmeans_labels).value_counts().sort_index()}\n")
        print(f"Metrics:")
        for metric, value in results['metrics']['kmeans'].items():
            print(f"  {metric}: {value:.4f}")
        print()
    
    # ========================================================================
    # Hierarchical Clustering
    # ========================================================================
    if 'hierarchical' in methods:
        print("="*80)
        print("HIERARCHICAL CLUSTERING")
        print("="*80)
        
        # Compute linkage matrix
        linkage_matrix = linkage(clustering_data[markers], method='ward')
        
        # Create dendrogram
        plt.figure(figsize=(12, 6))
        dendrogram(linkage_matrix, no_labels=True, color_threshold=0)
        plt.title('Hierarchical Clustering Dendrogram', fontsize=14, fontweight='bold')
        plt.xlabel('Sample Index', fontsize=12)
        plt.ylabel('Distance', fontsize=12)
        plt.tight_layout()
        for fmt in plot_formats:
            plt.savefig(f"{out_dir}/hierarchical_dendrogram.{fmt}", dpi=dpi, bbox_inches='tight')
        plt.show()
        
        # Cut tree to get clusters
        hierarchical_labels = fcluster(linkage_matrix, t=n_clusters, criterion='maxclust') - 1
        clustering_data['hierarchical'] = hierarchical_labels
        
        results['models']['hierarchical'] = linkage_matrix
        
        # Calculate metrics
        results['metrics']['hierarchical'] = {
            'silhouette': silhouette_score(clustering_data[markers], hierarchical_labels),
            'davies_bouldin': davies_bouldin_score(clustering_data[markers], hierarchical_labels),
            'calinski_harabasz': calinski_harabasz_score(clustering_data[markers], hierarchical_labels)
        }
        
        print(f"Cluster distribution:\n{pd.Series(hierarchical_labels).value_counts().sort_index()}\n")
        print(f"Metrics:")
        for metric, value in results['metrics']['hierarchical'].items():
            print(f"  {metric}: {value:.4f}")
        print()
    
    # ========================================================================
    # DBSCAN Clustering
    # ========================================================================
    if 'dbscan' in methods:
        print("="*80)
        print("DBSCAN CLUSTERING")
        print("="*80)
        
        dbscan_model = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
        dbscan_labels = dbscan_model.fit_predict(clustering_data[markers])
        
        clustering_data['dbscan'] = dbscan_labels
        results['models']['dbscan'] = dbscan_model
        
        # Calculate metrics (excluding noise points labeled as -1)
        if len(np.unique(dbscan_labels)) > 1 and -1 not in np.unique(dbscan_labels):
            results['metrics']['dbscan'] = {
                'silhouette': silhouette_score(clustering_data[markers], dbscan_labels),
                'davies_bouldin': davies_bouldin_score(clustering_data[markers], dbscan_labels),
                'calinski_harabasz': calinski_harabasz_score(clustering_data[markers], dbscan_labels),
                'n_clusters': len(np.unique(dbscan_labels[dbscan_labels != -1])),
                'n_noise': np.sum(dbscan_labels == -1)
            }
        else:
            mask = dbscan_labels != -1
            if np.sum(mask) > 0 and len(np.unique(dbscan_labels[mask])) > 1:
                results['metrics']['dbscan'] = {
                    'silhouette': silhouette_score(clustering_data[markers][mask], dbscan_labels[mask]),
                    'davies_bouldin': davies_bouldin_score(clustering_data[markers][mask], dbscan_labels[mask]),
                    'calinski_harabasz': calinski_harabasz_score(clustering_data[markers][mask], dbscan_labels[mask]),
                    'n_clusters': len(np.unique(dbscan_labels[mask])),
                    'n_noise': np.sum(dbscan_labels == -1)
                }
            else:
                results['metrics']['dbscan'] = {
                    'n_clusters': len(np.unique(dbscan_labels[dbscan_labels != -1])),
                    'n_noise': np.sum(dbscan_labels == -1)
                }
        
        print(f"Cluster distribution:\n{pd.Series(dbscan_labels).value_counts().sort_index()}\n")
        print(f"Metrics:")
        for metric, value in results['metrics']['dbscan'].items():
            print(f"  {metric}: {value}")
        print()
    
    # ========================================================================
    # Gaussian Mixture Model
    # ========================================================================
    if 'gmm' in methods:
        print("="*80)
        print("GAUSSIAN MIXTURE MODEL")
        print("="*80)
        
        gmm_model = GaussianMixture(
            n_components=n_clusters, 
            covariance_type=gmm_covariance_type,
            random_state=random_state
        )
        gmm_labels = gmm_model.fit_predict(clustering_data[markers])
        
        clustering_data['gmm'] = gmm_labels
        results['models']['gmm'] = gmm_model
        
        # Calculate metrics
        results['metrics']['gmm'] = {
            'silhouette': silhouette_score(clustering_data[markers], gmm_labels),
            'davies_bouldin': davies_bouldin_score(clustering_data[markers], gmm_labels),
            'calinski_harabasz': calinski_harabasz_score(clustering_data[markers], gmm_labels),
            'bic': gmm_model.bic(clustering_data[markers]),
            'aic': gmm_model.aic(clustering_data[markers])
        }
        
        print(f"Cluster distribution:\n{pd.Series(gmm_labels).value_counts().sort_index()}\n")
        print(f"Metrics:")
        for metric, value in results['metrics']['gmm'].items():
            print(f"  {metric}: {value:.4f}")
        print()
    
    # ========================================================================
    # Generate Visualizations
    # ========================================================================
    print("="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    # 3D Scatter Plots (if 3 markers)
    if len(markers) == 3:
        print("Creating 3D scatter plots...")
        n_methods = len(methods)
        ncols = min(3, n_methods)
        nrows = int(np.ceil(n_methods / ncols))
        
        fig = plt.figure(figsize=(ncols * 6, nrows * 5))
        
        for idx, method in enumerate(methods):
            ax = fig.add_subplot(nrows, ncols, idx + 1, projection='3d')
            
            scatter = ax.scatter(
                clustering_data[markers[0]], 
                clustering_data[markers[1]], 
                clustering_data[markers[2]],
                c=clustering_data[method], 
                cmap='tab10', 
                alpha=0.6, 
                s=10
            )
            
            ax.set_xlabel(markers[0], fontsize=10)
            ax.set_ylabel(markers[1], fontsize=10)
            ax.set_zlabel(markers[2], fontsize=10)
            ax.set_title(f'{method.upper()} Clustering', fontsize=12, fontweight='bold')
            plt.colorbar(scatter, ax=ax, label='Cluster', shrink=0.8)
        
        plt.tight_layout()
        for fmt in plot_formats:
            plt.savefig(f"{out_dir}/3d_scatter_all_methods.{fmt}", dpi=dpi, bbox_inches='tight')
        plt.show()
    
    # 2D Pairwise Scatter Plots
    print("Creating 2D pairwise scatter plots...")
    if len(markers) >= 2:
        # Generate all unique pairs
        from itertools import combinations
        marker_pairs = list(combinations(markers, 2))
        
        n_methods = len(methods)
        n_pairs = len(marker_pairs)
        
        fig, axes = plt.subplots(n_methods, n_pairs, figsize=figsize_2d)
        
        # Handle case of single method or single pair
        if n_methods == 1:
            axes = axes.reshape(1, -1)
        if n_pairs == 1:
            axes = axes.reshape(-1, 1)
        
        for method_idx, method in enumerate(methods):
            for pair_idx, (m1, m2) in enumerate(marker_pairs):
                ax = axes[method_idx, pair_idx]
                
                scatter = ax.scatter(
                    clustering_data[m1], 
                    clustering_data[m2], 
                    c=clustering_data[method], 
                    cmap='tab10', 
                    alpha=0.5, 
                    s=5
                )
                
                ax.set_xlabel(m1, fontsize=10)
                ax.set_ylabel(m2, fontsize=10)
                
                if pair_idx == 0:
                    ax.set_ylabel(f"{method.upper()}\n{m2}", fontsize=10, fontweight='bold')
                
                if method_idx == 0:
                    ax.set_title(f'{m1} vs {m2}', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        for fmt in plot_formats:
            plt.savefig(f"{out_dir}/2d_scatter_pairwise.{fmt}", dpi=dpi, bbox_inches='tight')
        plt.show()
    
    # ========================================================================
    # Cluster Profile Heatmaps
    # ========================================================================
    print("Creating cluster profile heatmaps...")
    
    n_methods = len(methods)
    ncols = min(3, n_methods)
    nrows = int(np.ceil(n_methods / ncols))
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 5))
    
    if n_methods == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, method in enumerate(methods):
        # Calculate cluster means
        cluster_means = clustering_data.groupby(method)[markers].mean()
        results['cluster_profiles'][method] = cluster_means
        
        # Create heatmap
        sns.heatmap(
            cluster_means.T, 
            annot=True, 
            fmt='.2f', 
            cmap='RdBu_r', 
            center=0, 
            ax=axes[idx],
            cbar_kws={'label': 'Expression (Z-score)'},
            linewidths=0.5,
            linecolor='gray'
        )
        
        axes[idx].set_title(f'{method.upper()} Cluster Profiles', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Cluster', fontsize=11)
        axes[idx].set_ylabel('Marker', fontsize=11)
    
    # Hide unused subplots
    for idx in range(n_methods, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    for fmt in plot_formats:
        plt.savefig(f"{out_dir}/cluster_profiles_heatmap.{fmt}", dpi=dpi, bbox_inches='tight')
    plt.show()
    
    # ========================================================================
    # Save Results
    # ========================================================================
    print("Saving results...")
    
    # Save cluster assignments
    clustering_data.to_csv(f"{out_dir}/cluster_assignments.csv", index=True)
    
    # Save cluster profiles
    with open(f"{out_dir}/cluster_profiles.txt", 'w') as f:
        for method in methods:
            f.write(f"\n{'='*80}\n")
            f.write(f"{method.upper()} CLUSTER PROFILES\n")
            f.write(f"{'='*80}\n\n")
            f.write(results['cluster_profiles'][method].to_string())
            f.write("\n\n")
    
    # Save metrics
    with open(f"{out_dir}/clustering_metrics.txt", 'w') as f:
        for method in methods:
            f.write(f"\n{'='*80}\n")
            f.write(f"{method.upper()} METRICS\n")
            f.write(f"{'='*80}\n\n")
            for metric, value in results['metrics'][method].items():
                f.write(f"{metric}: {value}\n")
            f.write("\n")
    
    # Save summary
    with open(f"{out_dir}/clustering_summary.txt", 'w') as f:
        f.write(f"CLUSTERING SUMMARY\n")
        f.write(f"{'='*80}\n\n")
        f.write(f"Data shape: {clustering_data.shape}\n")
        f.write(f"Markers used: {', '.join(markers)}\n")
        f.write(f"Methods used: {', '.join(methods)}\n")
        f.write(f"Number of clusters: {n_clusters}\n\n")
        
        for method in methods:
            f.write(f"\n{method.upper()}:\n")
            f.write(f"  Cluster sizes: {clustering_data[method].value_counts().sort_index().to_dict()}\n")
    
    print(f"\nAll results saved to: {out_dir}/")
    print("="*80)
    
    # Update results with final data
    results['data'] = clustering_data
    
    return results


# Example usage:
"""
# Assuming you have your data ready
results = cluster_cells(
    data=scaled_sc_criteria_df,
    markers=["Hu.CD45RA", "Hu.CD45RO", "Hu.CD62L"],
    methods=['kmeans', 'hierarchical', 'gmm'],
    n_clusters=4,
    out_dir='my_clustering_results',
    plot_formats=['png', 'pdf'],
    dpi=300,
    optimize_k=True,
    random_state=42
)

# Access results
clustered_data = results['data']
cluster_profiles = results['cluster_profiles']
metrics = results['metrics']
models = results['models']

# Add cluster labels back to your anndata object
mdata["prot"].obs['kmeans_clusters'] = results['data']['kmeans']
mdata["prot"].obs['hierarchical_clusters'] = results['data']['hierarchical']
mdata["prot"].obs['gmm_clusters'] = results['data']['gmm']
mdata["prot"].obs['dbscan_clusters'] = results['data']['dbscan']
"""