#!/usr/bin/env python3
"""
Chapter 5: Topological Federated Learning Experiment Runner
"""

import os
import sys
from topological_server import TopologicalServer

def main():
    print("🚀 Starting Chapter 5: Topological Federated Learning")
    print("=" * 60)
    print("Novelty: Geometric Intelligence for Zero-Day Detection")
    print("=" * 60)
    
    # Check if data directories exist
    required_dirs = [
        "/Volumes/MukeUsb/Federated/datasets/clients/",
    ]
    
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            print(f"❌ Error: Data directory not found: {dir_path}")
            print("Please ensure your dataset is properly set up.")
            return 1
    
    # Initialize and run the topological server
    try:
        server = TopologicalServer(num_clients=6)
        print("✅ Topological server initialized successfully")
        print("✅ Clients configured:")
        for client in server.clients:
            print(f"   - Client {client.client_id}: {client.dataset_type}")
        
        print("\n🎯 Starting topological federated training...")
        print("🔍 Features:")
        print("   • Persistent homology analysis")
        print("   • Manifold alignment with Ricci flow") 
        print("   • Topological anomaly detection")
        print("   • Zero-day threat identification")
        
        server.train_global_model(rounds=10)
        
        print("\n✅ Chapter 5 experiment completed successfully!")
        print("📊 Results saved in: logs_topological/")
        print("🚨 Zero-day alerts:", len(server.zero_day_alerts))
        
        # Print summary
        print("\n📈 Topological Analysis Summary:")
        for dataset in server.global_topology.keys():
            topology = server.global_topology[dataset]
            print(f"   {dataset}: Betti={topology['betti_numbers']}, "
                  f"Complexity={topology['topological_complexity']:.3f}")
        
    except Exception as e:
        print(f"❌ Error during experiment: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())